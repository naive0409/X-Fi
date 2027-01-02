# PROJECT_LOG — X-Fi-JEPA 多模态感知基础模型 Baseline

> 依据 `JEPAREADME.md`（v1.1, 2026-09-17）实现。本文档为持续更新的项目文档：命令手册 / 项目结构 / 数据集说明 / 模型结构 / 开发日志。
> 约定：所有训练由人工执行（命令见 §1）；agent 只准备代码并做轻量验证（冒烟测试等，也遵守单卡/空闲卡约定）。

## 0. 当前状态速览

| 项 | 状态 |
|:--|:--|
| 环境（xfi, torch 2.1.1+cu121） | ✅ 依赖齐（pandas 2.3.3 / h5py 3.16.0 / pyyaml 6.0.3）；`environment.yml` 已导出 |
| 数据 | ✅ 原始数据在 `/mnt/DataDrive164/wr/xrf55`（固定不动）；✅ 划分符号链接树 `data/XRF55_Dataset_split/` 已建好并验证 |
| 阶段 0（监督基线 A） | ✅ 完结：数据管线经官方 ckpt 验收（§1.3a，全模态 89.5%）；**A 组定为官方发布模型**（人工决策 2026-09-19，D22），§1.3 自训版降为可选对照 |
| 阶段 1（JEPA 预训练） | ✅ 完成：batch 512 / 100 epochs / 约 2 小时，结果检查通过（D19），产物 `jepa_checkpoints/20260918_135302_b512_lr5e-4_100ep/` |
| 阶段 2（下游对比 A_off/A'/B/B'/C） | ✅ 完成并汇总（§6 对比表 + D25/D27）：判据 ③✓（B−C macro +45.4pp）、判据 ④ WiFi✓/RFID✗；**核心对比 B' vs A'（自训原版）macro −1.0pp、WiFi-only +3.8pp** |
| 性能提升第一轮（B' 配方修正 + few-shot） | ✅ 完成（§7 清单 + D29）：**mirror 配方下 B' 追平原版**（macro 0.7171 ≥ 0.7162，worst +1.7pp），采纳为默认 finetune 配方；few-shot 10% 标签下 JEPA 仅 +0.4pp——SSL 优势未显现，归因与下轮方案见 D29 |
| 性能提升第二轮（辅助损失 + WiFi0.7 掩码） | ✅ 完成（§7 第二轮表 + D31）：**总目标达成——R3.3 macro 0.7426 超过 A'（+2.6pp）与 A_off（+2.2pp），全模态 0.8964 全组最高，WiFi-only +10.1pp**；剩余短板 worst-subset（RFID-only） |
| 性能提升第四轮（①22000 数据扩展 + ②步数预算） | ✅ 完成（§7 第四轮表 + D38）：**R4.6 macro 0.7634 创新高——vs A' 7/7 全胜（+4.7pp）、vs A_off +4.3pp 且 worst-subset 0.4386 首次反超（RFID-only 短板攻克）、WiFi-only 0.7395（vs A_off +17.9pp）**；步数假说证实（b64 +1.8pp） |
| 性能提升第五轮（因子合并 run） | ✅ 完成（§7 第五轮 + D39）：**因子不可加**——22000 语料 + b64 合并 run macro 0.7266，比两个单因子都差；**最终配方定格 = pretrain_aux_22000 (epoch_100) + mirror 微调（b512）= macro 0.7634**；b64 路线证伪封存；待办=标签效率曲线 + 探针选点（可选） |
| 性能提升第三轮（R4 均衡练习 + 块掩码） | ✅ 完成（§7 第三轮表 + D35）：R4.3 macro 0.7410 与 R3.3 打平（判定门未过）——**两轮配方收敛于同一平台（~0.74），"仅预训练融合层 + 同分布数据"的天花板已到**；轮巡/块掩码按设计工作但无增量；下一轮候选（数据扩展/步数预算/解冻末层/消融）等人工决策，见 D35 |
| 服务器 | 3× Tesla V100-32GB **公用**：先 `nvidia-smi` 挑空闲卡，`CUDA_VISIBLE_DEVICES=<N>` 指定，一次一张卡 |

---

## 1. 命令手册（需人工运行的命令）

> 所有命令都在 `XRF55_HAR/` 目录下执行（骨干 .pt 相对路径）。
> **GPU 约定**：先 `nvidia-smi` 看空闲卡，命令前加 `CUDA_VISIBLE_DEVICES=<N>`（脚本内部固定用"卡 0"，该前缀把它映射到第 N 张物理卡）。骨干 .pt 是 CUDA 存档，构建模型时就会占卡，务必带前缀。
> **时长（V100 实测）**：batch 16 时预训练 ~1.7-2.5 s/it（100 epochs 约 2-3 天）；**batch 256（pin_memory=false）稳态 ~1-1.5 s/it，100 epochs 约 2-2.5 小时**（推荐，已默认关闭 pin_memory，见 D16）。⚠️ 加大 batch 后建议把 `optim.lr` 从 5e-4 提到 1e-3（5e-4 按 README 的 batch 16 调配）；批量改动请在 JEPACHANGES.md 记一笔。下游线性探测同理（`configs/eval_methods.yaml`，冻结特征下 30 epoch 通常已够）。
> **run 命名约定（2026-09-19 新增）**：训练/评估脚本都支持 `--run-name`（缺省=当前时间精确到秒）；每次 run 的全部产物（checkpoint/CSV/tensorboard/config 快照/results.json）存放在各自的 run 目录下，**互不覆盖**。

### 1.0 安装依赖

```bash
conda run -n xfi pip install pandas h5py pyyaml   # ✅ 已完成（2026-09-18）
conda run -n xfi pip install tensorboard          # ✅ 已完成（2026-09-19 人工安装，2.21.0；TB 记录已启用）
```

### 1.1 数据准备（✅ 已由 agent 完成，备查/重建）

```bash
conda run -n xfi python make_xrf55_split.py
```

| 部分 | 含义 |
|:--|:--|
| `make_xrf55_split.py`（agent 新写） | 按官方划分（每动作 20 试验，trial≤14 训练 / ≥15 测试）生成 `data/XRF55_Dataset_split/{train,test}_data/{RFID,WiFi,mmWave}/SceneN/SceneN/*.npy` 纯符号链接树（train 46200 + test 19800 链接 = 22000 样本×3 模态），不复制不移动原始数据 |
| 幂等性 | 重复运行跳过已有链接 |

### 1.2 数据抽检（✅ 已完成）

train 15400 / test 6600；实测形状 **WiFi (270, 1000)**、**RFID (23, 148)**、**mmWave (17, 256, 128)**；标签 0–54。

### 1.3a 阶段 0 快速验收：官方 checkpoint 过我们的数据管线（几分钟，先跑）

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python validate_all.py --dataset ../data/XRF55_Dataset_split --pt_weights ./pre-trained_weights/XRF55_har_checkpoint.pt
```

| 部分 | 含义 |
|:--|:--|
| `--pt_weights .../XRF55_har_checkpoint.pt` | X-Fi 官方发布的 XRF55 HAR 模型（已就位）。用它在自建 test split 上评估 |
| 验收意义 | 7 组合精度与论文量级一致（全模态 ~80% 区间）⇒ 数据组织+划分与官方训练口径对齐；偏差大先排查数据 |

### 1.3 阶段 0 主命令：原版 X-Fi 监督训练（自训基线 A；正式对比的 A 组此前用官方 ckpt，自训版用于对照，见 D22/D26）

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python run_xfi_baseline.py --run-name <run名>
# few-shot 变体（10% 标签，标签池与 JEPA few-shot 组完全一致，见 D28）：
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python run_xfi_baseline.py --label-fraction 0.1 --run-name A_xfi_lab10
```

| 部分 | 含义 |
|:--|:--|
| `run_xfi_baseline.py`（2026-09-19 新增的忠实包装） | **完全复刻原版 `run.py` 的训练设置**（同数据/`collate_fn_padd`/`X_Fi(model_depth=5, num_classes=55)`/种子 3407 位置/`utils.har_train` AdamW@1e-4/100 epochs/batch 16），仅把产物目录从共享的 `./pre-trained_weights/` 改为 `xfi_baseline_runs/<run名>/`。`run.py`/`utils.py` 原文件零改动 |
| `--run-name <run名>` | 同 §1.6 约定，缺省当前时间到秒；run 目录内含 `args.yaml` 快照 + `checkpoint_<时间戳>.pth`（原版行为：训练结束存 last model） |
| `--label-fraction <f>` | **（2026-09-20 新增）** few-shot 协议：按类分层抽取 f 比例的训练标签；候选池排除标准 5% val（seed 3407+7），抽样 seed 3407+11——与下游 JEPA few-shot 组**完全相同的有标签样本** |
| `--epochs / --batch-size / --lr` | 可覆盖（默认 100/16/1e-4 = 原版协议值）；**改了就偏离协议 A**，需记录 |
| `--dry-run` | 只构建数据/模型并打印输出路径，不训练 |
| 覆盖安全性 | **不会覆盖任何东西**：`har_train` 的 checkpoint 文件名带秒级时间戳（`utils.py` L89-90），且新包装按 run 分目录，与官方 ckpt、JEPA 产物互不干扰 |
| 预期输出 | 每 epoch Accuracy/Loss，每 5 epoch 测试集验证并打印 best（原版行为：只在 stdout 记录，不存 best ckpt）；时长 ~2-3 天（batch 16 全标签）；lab10 约 30 分钟（batch 512） |
| 验收 | 损失正常下降、无 NaN；§1.4（把 `--pt_weights` 指向 run 目录里的 checkpoint）全模态精度 ~80% 区间，与官方 ckpt（§1.3a 89.5%）对照 |

原版原始调用方式保留备查（产物混在 `pre-trained_weights/`、仅时间戳区分，不推荐）：
```bash
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python run.py --dataset ../data/XRF55_Dataset_split
```

### 1.4 阶段 0 收尾：评估自训 checkpoint（~7 分钟）

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python validate_all.py --dataset ../data/XRF55_Dataset_split --pt_weights ./pre-trained_weights/checkpoint_<时间戳>.pth
```

### 1.6 阶段 1 主命令：JEPA 预训练（~2-3 天）

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python jepa_pretrain.py --config configs/jepa_baseline.yaml --run-name <run名>
```

| 部分 | 含义 |
|:--|:--|
| `--config configs/jepa_baseline.yaml` | 全部超参所在：seed 3407；batch 16；AdamW lr 5e-4 / wd 0.05，5 epoch warmup + 余弦；100 epochs；EMA 0.996→1.0 余弦；模态保留概率 [mmWave .5, WiFi .9, RFID .5]；词元掩码率 0.25；predictor 4 层 |
| `--run-name <run名>` | **（2026-09-19 新增）** 本次训练的唯一命名，手动指定便于区分实验（如 `b512_lr5e-4_tokenmask0.25`）；缺省为当前时间精确到秒。该 run 的全部产物（checkpoint、train_log.csv、tensorboard、config 快照）都存放在 `jepa_checkpoints/<run名>/` 下，**不同 run 互不覆盖** |
| `--dataset <路径>` | （可选）覆盖 config 里的数据根目录，默认即 `../data/XRF55_Dataset_split` |
| `--resume <ckpt>` | （可选）从断点续训，需同时传同一个 `--run-name`，如 `--resume ./jepa_checkpoints/<run名>/last.pth --run-name <run名>` |
| `--limit-train-batches N` / `--epochs N` | 调试用，正式训练不传 |
| 预期输出 | 开训前先打印 `BN warmup: 50 forward-only batches ...`（约半分钟）和 train/val 划分（默认 13860/1540）。每 epoch：JEPA loss、z_tgt std（<0.1 会告警塌缩）、词元掩码率、7 种子集采样频率、EMA momentum、**val: loss / explained var**（留出 10% 训练集上的确定性 SSL 验证：全模态、无词元掩码）；val loss 创新低时打印 `[best] ... best_val.pth updated`。产物（都在 `<run名>/` 内）：`train_log.csv`（含 val_loss/val_expl_var 列）+ tensorboard（Loss/train_step、Loss/train_epoch、Metrics/ztgt_std、Optim/lr、Optim/ema_momentum、Sampling/freq_*、**Val/loss、Val/explained_var**）+ `config.yaml` 快照 + **`best_val.pth`（验证 SSL 损失最低的权重——⚠️ 仅作诊断产出，见 D34：该判据偏向低信息量检查点，下游请用 `epoch_100.pth`）** + `last.pth`（run 内每 epoch 覆盖，供续训）+ `epoch_XXX.pth`（每 10 epoch 长期保留；单 ckpt 约 400MB）。健康曲线参考 D18/D19；**收敛判据建议看解释方差而非绝对 loss**（D19） |
| 验收（§5.4 判据 1/2） | 损失稳定下降、无 NaN；z_tgt std 不塌缩（>0.1 量级） |

### 1.7 阶段 2 命令：下游评估（按方法分条跑；或用 §1.8 一键）

```bash
# A 组：原版监督模型 = X-Fi 官方发布 checkpoint（人工决策 2026-09-19，避免重复原版训练；自训对照可选，跑 §1.3 后替换路径即可）
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python jepa_downstream.py --method xfi_supervised --dataset ../data/XRF55_Dataset_split --xfi-weights ./pre-trained_weights/XRF55_har_checkpoint.pt

# B 组：JEPA 预训练 + 线性探测（只训分类头）；--run-name 建议注明所用预训练 ckpt
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python jepa_downstream.py --method jepa_linear_probe --dataset ../data/XRF55_Dataset_split --pretrained ./jepa_checkpoints/20260918_135302_b512_lr5e-4_100ep/epoch_100.pth --run-name B_probe_ep100

# B' 组：JEPA 预训练 + 微调（projector+X_Fusion lr 1e-5，头 lr 1e-4）
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python jepa_downstream.py --method jepa_finetune --dataset ../data/XRF55_Dataset_split --pretrained ./jepa_checkpoints/20260918_135302_b512_lr5e-4_100ep/epoch_100.pth --run-name Bp_ft_ep100

# C 组：随机初始化 + 线性探测（下界；无需 checkpoint）
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python jepa_downstream.py --method random_init --dataset ../data/XRF55_Dataset_split --run-name C_random_init
```

| 部分 | 含义 |
|:--|:--|
| `--method` | 方法开关（人工需求"方便切换"）：`xfi_supervised` / `jepa_linear_probe` / `jepa_finetune` / `random_init`，四组共用同一评估器，口径一致 |
| **配方变体与 few-shot（2026-09-20 新增，D28）** | ① `--config configs/eval_methods_warmstart.yaml`：B' 热启动变体（backbone_lr 1e-4，其余同默认）；② `--config configs/eval_methods_mirror.yaml`：镜像 A' 配方（backbone_lr 1e-4 恒定、wd 0.01、无调度器、无 val 留出、last-model）——与 A' 唯一差异=JEPA 初始化；③ `--label-fraction 0.1`（或 0.05/0.01）：few-shot 协议，从去 val 的 train 池按类分层抽标签（seed 3407+11），与 `run_xfi_baseline.py --label-fraction` 完全同标签样本；results.json 记录 `label_fraction/n_train_labeled/n_val` |
| **best/last 权重（2026-09-19 新增）** | 探测/微调从 train 内部按标签分层留出 10% 做验证（不碰 test，无泄漏），每 `eval_every`（默认 1）epoch 按 `eval.selection_metric`（默认 `acc_all`，可选 macro_avg/worst_subset）评估验证集；**`best.pth` = 验证指标最优权重**，`last.pth` = 最终权重，均存 `jepa_eval_results/<run名>/`；结束后 test 上**同时报告 best 与 last 两套精度**，results.json 的 headline `accuracy` = best（`accuracy_last_model` 并列给出） |
| `--pretrained` | `jepa_pretrain.py` 产出的 checkpoint（读其中 `online_state`；`last.pth` 或 `epoch_XXX.pth`） |
| `--xfi-weights` | A 组用的完整 `X_Fi` checkpoint（官方发布版或 §1.3 自训版） |
| 探测/微调超参 | `configs/eval_methods.yaml`（epochs / lr / warmup / 探测期模态采样概率等） |
| 预期输出 | 7 子集逐项精度（样本粒度）+ **worst-subset** + macro 平均；JSON 存 `jepa_eval_results/<run名>/results.json`（含 TB 事件与 config 快照） |
| 时长（batch 512，V100 估算，以实测为准） | A 组仅评估 ~1 分钟；B/C 探测 100 epoch 各 ~50-70 分钟（`linear_probe.epochs: 30` 则 ~20 分钟）；B' 微调 100 epoch ~1.5-2 小时 |
| ⚠️ 口径提醒 | 对比表里 A 组数字必须来自本统一评估器（`--method xfi_supervised`，样本粒度+worst-subset）；§1.3a `validate_all.py` 的 89.5% 是 batch 粒度口径，仅作管线验收，不进对比表 |

### 1.8 阶段 2 一键脚本（替代 §1.7 逐条）

```bash
# 先编辑脚本头部：GPU_ID（空闲卡）、XFI_CKPT（§1.3 产出的 checkpoint 文件名）、JEPA_CKPT
bash jepa_eval.sh
```

| 部分 | 含义 |
|:--|:--|
| 脚本内变量 | `GPU_ID` / `DATASET` / `JEPA_CKPT`（已指向归档的 `epoch_100.pth`）/ `XFI_CKPT`（已默认官方发布 ckpt，A 组决策见 D22），改好即依次跑 A→B→B'→C 四组 |
| 产出 | `jepa_eval_results/` 下 4 份 JSON，即 §5.4 对比表的数据源（7 子集 × worst-subset） |

### 1.9 查看训练曲线（TensorBoard，装完 §1.0 的 tensorboard 后可用）

```bash
conda run -n xfi tensorboard --logdir jepa_checkpoints --port 6006
# 本机浏览器访问 http://<服务器IP>:6006 ；如端口被占换一个；远程访问可加 --bind_all（公用服务器慎用）或用 SSH 隧道
```

| 部分 | 含义 |
|:--|:--|
| `--logdir jepa_checkpoints` | 一次挂载全部预训练 run（每个 run 一个子目录，TB 里可勾选对比）；下游评估改 `--logdir jepa_eval_results` |
| 曲线面板 | Loss/train_step（逐 step）、Loss/train_epoch、Metrics/ztgt_std（塌缩监控，警戒线 0.1）、Metrics/token_mask_rate、Optim/lr、Optim/ema_momentum、Sampling/freq_*（7 子集采样频率）；下游为 Loss/train、Accuracy/train 与各子集 Accuracy |

### 1.5 模型构建冒烟测试（✅ agent 已通过，备查）

```bash
conda run -n xfi python -c "from X_Fi import X_Fi; X_Fi(model_depth=5, num_classes=55); print('model build OK')"
```

---

## 2. 项目结构

```
X-Fi/
├── JEPAREADME.md / PROJECT_LOG.md / JEPACHANGES.md   # 规格 / 项目文档 / 差异说明
├── README.md            # 官方说明（未动）
├── environment.yml      # ★ conda env export -n xfi（含 pandas/h5py/pyyaml/torch 等）
├── requirements.txt     # 人工注释掉 opencv（未提交改动，保持原样）
├── data/
│   ├── XRF55_Dataset -> /mnt/DataDrive164/wr/xrf55   # 原始数据符号链接（固定不动）
│   └── XRF55_Dataset_split/                          # ★ agent 生成的划分符号链接树（66000 链接）
└── XRF55_HAR/           # ← 唯一工作目录
    ├── X_Fi.py / run.py / utils.py / validate_all.py / XRF55_Dataset.py   # 原版，未动（对照基线）
    ├── X_Fi_backbone.py        # ★ X_Fi.py 副本+改造：forward_backbone 暴露 z_cm；X_Fi_Backbone（token_mask、冻结 extractor 钉 eval、mask_token）
    ├── jepa_modules.py         # ★ Predictor（4 层 pre-LN transformer）+ EMATargetEncoder（只 EMA projector+X_Fusion，extractor 共享引用，eval 钉死）
    ├── jepa_pretrain.py        # ★ 阶段 1：掩码入训练循环、SmoothL1 token 级、EMA 更新、防塌缩监控、checkpoint/resume、CSV 日志
    ├── jepa_downstream.py      # ★ 阶段 2：四挡方法切换（A/B/B'/C）+ 统一 7 子集 worst-subset 样本粒度评估
    ├── make_xrf55_split.py     # ★ 数据划分符号链接树生成（官方 14/6 试验划分）
    ├── run_xfi_baseline.py     # ★ 原版 X-Fi 自训包装（复刻 run.py 设置 + --run-name/--label-fraction，§1.3）
    ├── configs/eval_methods_warmstart.yaml # ★ B' 热启动变体（backbone_lr 1e-4）
    ├── configs/eval_methods_mirror.yaml    # ★ B' 镜像 A' 配方变体（恒定 lr/wd0.01/无val）
    ├── configs/jepa_aux.yaml               # ★ 预训练变体：跨模态辅助预测损失 + WiFi keep 0.7（D30）
    ├── configs/
    │   ├── jepa_baseline.yaml  # ★ 预训练全部超参（含模态保留概率表，§8-4 接口）
    │   └── eval_methods.yaml   # ★ 下游方法/探测超参
    ├── jepa_eval.sh            # ★ A/B/B'/C 对比一键脚本
    ├── backbone_models/        # 预训练骨干 .pt（RFID 小写名为 agent 加的符号链接）
    └── pre-trained_weights/XRF55_har_checkpoint.pt   # 官方发布模型（管线验收 + A 组参考）
# 运行时生成：XRF55_HAR/jepa_checkpoints/<run名>/（预训练 ckpt+CSV+TB）、XRF55_HAR/jepa_eval_results/<run名>/（评估 JSON+TB）、
#            XRF55_HAR/xfi_baseline_runs/<run名>/（自训 A：args.yaml + checkpoint_<时间戳>.pth）
```

---

## 3. 数据集说明（XRF55）

- **原始组织**（`/mnt/DataDrive164/wr/xrf55`，只读）：`SceneN/SceneN/{RFID,WiFi,mmWave}/<subject>_<action>_<trial>.npy`。
  - 文件名三段：subject（共 20 人：Scene1 11 人 + 其余各 3 人）_ action（01–55 = label）_ trial（01–20）。
  - 规模：22000 样本（Scene1 12100 + 其余各 3300）。
- **官方划分**（XRF55 `split_train_test.py`；X-Fi 论文 §5.1 声明沿用原划分）：每动作 20 试验中 **trial 01–14 → train（15400）、15–20 → test（6600）**；由 `make_xrf55_split.py` 以符号链接实现。
- **代码侧布局**（`XRF55_Dataset.py` 期望）：`<root>/{train_data,test_data}/{RFID,WiFi,mmWave}/SceneN/SceneN/*.npy`；同索引三模态文件名一一对应；label = 文件名第 2 段 − 1。
- **样本形状**（实测）：WiFi `(270, 1000)` float64 → **4 tokens**；RFID `(23, 148)` float64 → **5 tokens**；mmWave `(17, 256, 128)` float32 → **32 tokens**（均 512 维，token 数由骨干结构决定）。
- **预处理**：无（裸 `np.load`，collate 转 float32）。⚠️ 不要给数据加载加任何归一化（陷阱 9）。
- 数据本体永不移动；`data/XRF55_Dataset` 符号链接是唯一入口。

## 4. 模型结构

### 4.1 原版 X-Fi（已逐行核实）

```
X_Fi(model_depth=5, num_classes=55)                          # 总参数 32.94M
├── feature_extractor (=feature_extrator, 20.55M, 冻结)
│   ├── mmwave_feature_extractor  # children()[:-2] → (B,32,512)
│   ├── wifi_feature_extractor    # children()[:-2] → (B,4,512)
│   └── rfid_feature_extractor    # children()[:-3] → (B,5,512)
├── linear_projector   # 每模态 Conv1d(512,512,1)+BN+ReLU+Linear(N_tok,32)+ReLU → (B,32n,512)
│   # ⚠️ 被注释的 LiDAR pos_enc 原样保留
└── X_Fusion_block     # kv_layers(3×) → cross_modal_transformer 聚合 z_cm (B,32,512)
    │                  # → depth=5 轮 [逐在场模态 cross-attention → 拼回 → 重新聚合 z_cm]（KV 每轮不变）
    └── classification_head: mean+LayerNorm+Linear(512,55)
```

训练配置（`run.py`/`utils.py`）：AdamW lr=1e-4 只训 projector+X_Fusion；CE；100 epochs；batch 16/32；种子 3407；模态子集 collate 阶段逐 batch 采样（wifi .9/mm .5/rfid .6）。

### 4.2 X-Fi-JEPA（✅ 已实现，四文件见 §2）

```
online:  X_Fi_Backbone = extractor(冻结, eval 钉死, 与 EMA 共享同一实例)
         → linear_projector → [token_mask: 被掩 token 换可学习 mask_token(1,1,512) 广播]
         → X_Fusion.forward_backbone → z_cm (B,32,512)
target:  EMATargetEncoder = deepcopy(projector + X_Fusion)，参数+浮点 buffer 每步 EMA，
         momentum 0.996→1.0 余弦（I-JEPA）；整体永久 eval()（保留 BN 的人工确认方案）；
         输入恒全模态完整数据、无词元掩码
predictor: 4 层 pre-LN transformer (dim512/heads8/ffn2048) + 位置编码 + 推断标记 + 输出 LN
loss:    SmoothL1(predictor(z_cm), z_tgt.detach())，完整 token 级 (B,32,512)
optim:   AdamW lr 5e-4 / wd 0.05（projector + X_Fusion[去分类头] + predictor + mask_token），
         5 epoch warmup + 余弦；EMA 在每步 optimizer.step() 之后更新
mask:    模态级每 batch 一个列表（与原版机制一致；概率 wifi .9 / mm .5 / rfid .5，非空保证）
         + 词元级逐样本 (B,3,32)，率 0.25（mask_token 替换，chunk 逻辑零改动）
监控:    每 epoch 损失 / z_tgt token 级 std（对 batch 维，<0.1 告警）/ 子集采样频率 / 实际掩码率 / momentum
```

下游（`jepa_downstream.py`）：A=原版 X_Fi+完整 ckpt 仅评估；B=预训练 ckpt 冻结骨干+新分类头（classification_Head 结构，mean+LN+Linear）；B'=解冻 projector+X_Fusion（lr 1e-5）+头（lr 1e-4）；C=随机骨干+探测。评估统一 7 子集样本粒度 + worst-subset + macro，JSON 落盘。

---

## 5. 开发日志

### 2026-09-17（阶段 0：仓库核实 + 环境校验）

- **D1 仓库事实核实**：五个原版文件与 JEPAREADME §2 逐条一致。
- **D2 环境缺失依赖**：缺 pandas/h5py/pyyaml（只 import 不调用，但缺 yaml 时模型无法构建）。报告并给命令，人工执行。
- **D3 权重是 CUDA 存档**：torch.load 无 map_location 时在 CPU 机器会挂；新代码统一显式处理。
- **D4 数据目录小写 `data/`**（人工确认）。
- **D5 输入形状反推**（数据未到时）：WiFi in_ch=270、RFID in_ch=23、mmWave in_ch=17；token 数 32/4/5 与文档一致。
- **D6 RFID 权重文件名大小写不匹配（已修复）**：符号链接 `rfid_ResNet18.pt -> RFID_ResNet18.pt`（人工确认保留）。
- **D7 CPU 冒烟通过**：构建 + 7 子集前向 + 参数量（32.94M/12.39M/20.55M）。

### 2026-09-18（数据管线打通 + 阶段 0 解锁 + JEPA 代码实现）

- **D8 依赖复验**：人工安装后 `torch/pandas/h5py/yaml` 全部通过。
- **D9 数据布局不匹配诊断（阶段 0 首跑 num_samples=0 的根因）**：真实数据按 `SceneN/SceneN/{模态}` 平铺、无划分，与 `XRF55_Dataset.py` 期望结构不符 → glob 落空。数据本身完好（22000 样本×3 模态）。
- **D10 官方划分确认 + 符号链接方案**：XRF55 官方 `split_train_test.py` = trial≤14 训练/≥15 测试，X-Fi 论文声明沿用 → 新写 `make_xrf55_split.py`，生成 66000 个符号链接（train 15400/test 6600），不动 /mnt。实测形状 WiFi (270,1000)、RFID (23,148)、mmWave (17,256,128)；原版数据类+collate+X_Fi 真实数据端到端前向通过。`--dataset` 统一为 `../data/XRF55_Dataset_split`。
- **D11 人工新要求收录**：方法可切换（`--method` 四挡）；公用 3×V100 礼仪；发现官方 `XRF55_har_checkpoint.pt` 已就位 → 新增 §1.3a 管线验收命令。
- **D12 JEPA 代码实现（阶段 1+2 全部完成）**：`X_Fi_backbone.py`（复制+定点改造，见 JEPACHANGES §2）、`jepa_modules.py`、`jepa_pretrain.py`、`jepa_downstream.py`、两份 config、`jepa_eval.sh`、`environment.yml`、`JEPACHANGES.md`。原版五个文件零改动。
- **D13 实现期修掉的 bug**：① `jepa_pretrain.py` 子集频率统计对名字 `'all'` 做 KeyError 的查表（改为显式分支）；② `jepa_downstream.py` finetune 优化器参数组 lr 归属错误（projector 组误用 head_lr）；③ `--limit-eval-batches` 未生效（评估器补 max_batches 上限）；④ 草稿残留的死代码/未用 import 清理。
- **D14 冒烟测试结果（GPU，均为 1-2 iteration 轻量验证，测试后产物已删除）**：
  - 预训练全链路：24.99M 可训练参数（projector+X_Fusion[去头]+predictor+mask_token）；两级掩码正常记录（实际词元掩码率 ≈0.24）；loss 1.78 有限；**z_tgt std 0.389**（远高于 0.1 塌缩线）；EMA 首步 momentum 0.996 正常（曾疑为 0.998，查明是 `--epochs 1` 把 total_steps 压成 2 所致的测试假象，公式正确）；checkpoint/CSV 正常落盘。
  - 下游四路径：`random_init`（随机头精度 0.0182 ≈ 1/55，评估器统计口径正确）；`xfi_supervised`（官方 ckpt 严格加载成功，3 batch 精度 0.23-0.67 远超随机，口径兼容）；`jepa_linear_probe` 与 `jepa_finetune`（ckpt strict 加载 + 探测/微调循环 + 评估均跑通）。
- **D15 速度实测与建议**：V100 batch16 预训练 ~1.7-2.5 s/it → 100 epochs 约 2-3 天；探测同量级。已在 §1 前言给出提速旋钮（调大 batch_size / 减少探测 epochs / 断点续训 `--resume`）。正式训练时长请以人工实测为准。
- **D16 batch 256 崩溃排查（人工实测发现，已修复）**：现象——batch 128 正常（5.1GB/32GB），batch 256 在第一个 batch 崩于 DataLoader **pin_memory 线程** `CUDA error: invalid argument`。根因：pin 线程为在途 batch 锁定页内存（batch 256 时单 mmWave 张量 544MiB、三模态 ~850MiB/batch，4 workers×prefetch 2 ≈ 8 个在途 ≈ 6.8GB 锁定内存）；本机 `ulimit -l` 仅 64MiB，大块锁页分配（cudaHostAlloc，受 IOMMU/驱动限制）失败即报该误导性错误——与 GPU 显存无关。**修复**：`pin_memory` 改为 config 项且默认 false（`data.pin_memory`），并新增 `data.prefetch_factor`、`persistent_workers`；H2D 传输仅 ~85ms/batch 且与计算重叠，关闭几乎无损。验证：batch 256 + pin_memory=false 冒烟 3 迭代通过，稳态 ~1-1.5 s/it → 100 epochs 约 2-2.5 小时（较 batch16 提速 ~20 倍）。**附带提醒**：① lr 5e-4 是按 README 的 batch 16 配的，batch 128-256 建议改 `optim.lr: 1.0e-3`（偏差记录在案）；② batch 级模态采样在 batch 256 时每 epoch 仅 61 次子集抽取（batch16 时 963 次），子集频率的 epoch 间方差变大；③ **磁盘紧张**：/mnt 数据盘 100% 满（余 10.8GB，本管线只读不写，暂无影响），仓库分区 98% 满（余 53GB，够放 ~4-5GB checkpoint，但请留意），必要时调大 `log.save_every_epochs` 减少定期 checkpoint。
- **D17 预训练 loss 单调上升排查（batch 512，人工实测发现，已修复）**：人工 batch 512 训练 11 epoch，loss 1.59→3.91 单调上升（增速递减）、z_tgt std 稳定在 0.37-0.41。排查（用人工留下的 checkpoint 实测）：① 在线/EMA 分支 BN running stats 严重错位（在线 mmWave var 4.7e-5 vs EMA 0.275）；② **conv 权重范数从初始化 ~1.4 膨胀到 13**；③ z_cm/z_tgt 实测尺度 ~6-7（max 21.7）而 predictor 输出仅 1.25 → 逐元素误差 ~5，SmoothL1 处线性段 ≈3.9，与日志吻合。**根因**：`X_Fusion` 输出无终归一化 + 目标分支 BN 用滞后的 running stats 归一化，构成尺度正反馈（在线权重↑ → EMA 侧输出尺度↑ → 编码器被推得更大）；I-JEPA 无此问题因其 ViT/预测器末端均有 LayerNorm。此前 z_tgt std 监控测的是跨样本方差，测不出尺度漂移，故未报警。**修复三件套**：① 在线/EMA 两分支 forward 末端加 `out_norm=LayerNorm(512)`（EMA 侧参与 EMA 更新；state_dict 新增 `out_norm.*` 键，**与旧 ckpt 不兼容**，旧 ckpt 已归档 `jepa_checkpoints_b512_prefix/`）；② 新增 `bn_warmup_batches: 50`——开训前 50 个前向 batch（train 模式、全模态、无优化器步）使 BN running stats 收敛后整体同步进 EMA 分支（`sync_buffers_from`），消除冷启动移动靶；③ weight decay 排除 ndim≤1 参数（BN/LN/bias/mask_token）。
- **D18 修复验证（agent 代跑，batch 512 / lr 5e-4 / 5 epoch，产物已清理）**：loss **0.199 → 0.075 → 0.055 → 0.048 → 0.044** 单调下降（对照修复前同期 1.59 / 1.79 / 2.27 / 2.70 / 3.04 单调上升）；z_tgt std 0.192→0.160 缓降且未塌缩（0.16 >> 0.1 告警线；且 loss 0.044 高于"只预测均值"的下限 ~0.014，说明 predictor 学的是非平凡映射）。⚠️ 该验证传了 `--epochs 5`，EMA/cosine 日程被压缩（momentum 5 epoch 内升到 ~1.0），仅用于验证趋势；**正式训练必须不带 `--epochs`、按 config 的 100 epochs 跑**。1.3a 快速验收（人工跑）确认数据管线与官方 checkpoint 口径对齐：全模态 89.5% / mmWave 84.0% / mmWave+RFID 86.4% 等，与论文量级一致。
- **D19 阶段 1 正式训练完成检查（人工跑，batch 512，100 epochs，2026-09-18 13:53-15:52，约 2 小时）**：全部 100 epoch 完成、无 NaN；lr warmup+余弦、EMA momentum 0.996→1.0、词元掩码率 0.25、子集采样频率均符合 config。**loss 呈 U 形（0.199→min 0.018@ep9→0.13@ep40→0.096@ep100）的判定**：同期 ztgt_std 0.14→0.94——表征跨样本多样性（信息量）持续增长使预测任务绝对难度上升，绝对 loss 上升不代表退化；尺度锚定指标**解释方差**（1−2·loss/std²）从 ~0 单调升至 **0.78** 并平台。checkpoint 实测：out_norm γ≈1.04（无尺度漂移，D17 的病根未复发）、z_cm/z_tgt absmean ~0.82、std ~1.04（两支一致）、`epoch_100.pth` 可 strict 加载进下游管线（2-batch 探测冒烟通过，产物已清理）。**结论：预训练健康可用，进入阶段 2**。提示：绝对 loss 曲线不适合做阶段 1 收敛判据，以解释方差为准（后续脚本可考虑直接记录该指标）。
- **D20 按 run 归档 + TensorBoard（人工需求，2026-09-19）**：① `jepa_pretrain.py`/`jepa_downstream.py` 新增 `--run-name`（缺省当前时间精确到秒），run 的全部产物进独立目录（预训练 `jepa_checkpoints/<run名>/`：config.yaml 快照 + train_log.csv + TB 事件 + last.pth + epoch_XXX.pth；下游 `jepa_eval_results/<run名>/`：config.yaml + results.json + TB 事件），跨 run 零覆盖；`--resume` 需带同一 `--run-name`。② TB 记录：预训练逐 step loss + 逐 epoch loss/ztgt_std/掩码率/lr/momentum/子集频率；下游探测逐 epoch loss/acc + 最终各子集精度。tensorboard 包缺失，已按约定给出安装命令（§1.0），脚本做了优雅降级（未装时 CSV 照记、仅 TB 关闭）。③ 2026-09-18 的正式预训练产物已归档至 `jepa_checkpoints/20260918_135302_b512_lr5e-4_100ep/`（§1.7 的 `--pretrained` 路径已同步更新）。两条路径均冒烟通过（未装 TB 的降级分支）。
- **D21 下游 batch 提升（人工需求，2026-09-19）**：`eval_methods.yaml` 的 `train_batch_size` 16→256、`test_batch_size` 32→256。要点：① test 批次是纯推理，BN 在 eval 模式 + 精度按样本粒度累计 → **批次大小对精度零影响**，纯提速；② train 批次影响 B/B'/C 三组的训练协议，**三组共用同一 config，数值自动保持可比**（对比的是表征质量，口径统一即可；与 A 组监督协议本就不同，不影响结论解读）；③ 注意 batch 级模态子集采样在 batch 256 时每 epoch 仅 61 次抽取（同 D16 提示，100 epoch 总量 6100 次足够）；④ probe 的 head lr 1e-3 在 batch 256 下仍然稳妥（线性探测对该超参不敏感），若头训练曲线过早平台可试 2e-3；⑤ 本下游 DataLoader 未开 pin_memory，D16 的锁页问题不适用。batch 256 + 真实 epoch_100 ckpt 冒烟通过（GPU0 空闲卡）。
- **D22 A 组协议决策 + 下游 batch 512（人工决策，2026-09-19）**：① **A 组 = X-Fi 官方发布 checkpoint**（`pre-trained_weights/XRF55_har_checkpoint.pt`）——人工不愿重复原版 2-3 天监督训练；该 ckpt 即论文原协议（batch 16 / 种子 3407 / 原模态采样）的产物，且 §1.3a 已验证其在我们自建划分上全模态 89.5%、与论文量级一致，作为"全监督上限参照"成立。§1.3 自训版降为可选（将来想复核作者协议时再跑）。② **读表注意**：核心科学对比是 **B vs C**（同探测协议：JEPA 表征 vs 随机初始化表征）；A 的训练协议与探测不同，作上限参照解读。③ A 组进对比表的数字以 `jepa_downstream --method xfi_supervised` 的统一评估器为准（样本粒度 + worst-subset）；§1.3a validate_all 的 89.5% 是 batch 粒度口径、仅作管线验收，两者不混用。④ 下游 batch 人工提至 **512** 并验证可跑（train+test；eval_methods.yaml 注释已同步）。⑤ `jepa_eval.sh` 的 `XFI_CKPT` 默认已指向官方 ckpt、`JEPA_CKPT` 指向归档的 `epoch_100.pth`。
- **D23 best 权重机制（人工需求"要 validation 上性能最好的权重"，2026-09-19）**：① 人工已自行安装 **tensorboard**（事件文件确认生成，降级分支不再触发）。② **阶段 2（探测/微调）**：train 内按标签分层留出 10%（13860/1540，从文件名解析标签、零数据加载）作验证集——**不碰 test，无选择泄漏**；每 `eval_every`（默认 1）epoch 按 `eval.selection_metric`（默认 acc_all）评验证集，**best.pth = 验证最优权重**（探测 ~0.3MB、微调 ~50MB），`last.pth` = 最终权重；结束在 test 上同时报告 best 与 last 两套精度，results.json 的 headline `accuracy` = best、`accuracy_last_model` 并列。注意：B/C 因留出 10% 少用 1540 个训练样本，相对官方 A（全量训练）是保守侧偏差，读表时知悉。③ **阶段 1（预训练）**：无标签无分类精度，"best"定义为**留出集上 SSL 验证损失最低**（确定性协议：全模态、无词元掩码；Val/loss 与 Val/explained_var 进 CSV/TB）→ `best_val.pth`；`--resume` 会恢复 best 基线继续比较。④ 两路径冒烟通过（GPU0）。原 9-18 归档 run 无 val 列/无 best_val.pth（当时机制未存在），其 epoch_100 继续有效。
- **D24 归档 run 的最优预训练权重甄别 + val_split 降至 0.05（人工需求，2026-09-19）**：① 对 `20260918_135302_b512_lr5e-4_100ep` 的全部 10 个快照做事后确定性 SSL 验证（留出 5%=770 样本、分层、seed 3407+7，与训练脚本同一规则）。结果：**epoch_100.pth 最优**（val_loss 0.01171、expl_var 0.978；epoch_090 0.01200/0.9776、epoch_080 0.01335/0.9751 次之；epoch_030-040 最差 ~0.034，与 D19 的 loss U 形一致——早期表征信息量低所以"好预测"，中期表征快速丰富导致任务变难，末期 predictor 追上）。val 曲线后 5 个快照单调改善，epoch_100 也是 I-JEPA 惯例的自然选择（EMA 编码器最收敛）。**结论：阶段 2 用 epoch_100.pth**（= last.pth 同一状态）。注意 ep80/90/100 差距很小（0.0133/0.0120/0.0117），若想进一步确认可对 epoch_090 做对照探测（可选）。② `val_split` 两处 config 均 0.1 → **0.05**（人工要求；预训练 train/val = 14630/770，下游同），减少 B/C 的训练数据让渡。
- **D25 阶段 2 四组结果汇总与 §5.4 验收（2026-09-19，人工执行，结果目录 `jepa_eval_results/{20260919_101005, B_probe_ep100, Bp_ft_ep100, C_random_init}`）**：对比表见 §6。判定：**判据 ③ 通过**（B−C macro **+45.4pp**，远超 2pp 门槛——JEPA 预训练确学到可迁移表征）；**判据 ④ 部分通过**（WiFi-only +54.9pp > 全模态 +41.4pp ✓；RFID-only 仅 +6.7pp ✗——C 组随机融合在 RFID-only 已达 26.3%，冻结 RFID 提取器特征可被随机融合近似线性读出、天花板效应）。亮点：**B' 的 WiFi-only 0.6005 > A 0.5606**——JEPA 预训练+微调在核心模态单模态上超过全监督官方模型。口径备注：A/B 于 best/last 机制上线前运行（B 为 last-model 口径、A 为官方 ckpt 直接评估），B'/C 为 best-by-val 口径（C 的 best=last 数值相同）；如需严格同口径可重跑 B（~1h），不影响判据结论。C 组并非纯随机水平（mmWave≈1.7% 机会水平，但 RFID 系 26-29%）：冻结提取器的信息经随机融合仍部分可达，C 是"随机融合+冻结特征"的下界而非机会水平下界——这使判据 ③ 的通过更保守、更可信。
- **D26 自训 A 组的 run 包装（人工需求，2026-09-19）**：人工决定自训原版 X-Fi 作 A 组对照。① **覆盖安全结论**：原版 `run.py`/`utils.py` 的 checkpoint 文件名带秒级时间戳（`utils.py` L89-90），每次运行都是新文件——**不会覆盖**官方 ckpt 或任何现有产物；问题是所有 run 混在 `pre-trained_weights/` 仅靠时间戳区分。② 新增 **`run_xfi_baseline.py`**：忠实包装（完全复刻 `run.py` 的数据/种子位置/模型/`utils.har_train` 调用链，原文件零改动），产物按 `--run-name` 归档到 `xfi_baseline_runs/<run名>/`（含 `args.yaml` 快照），支持 `--epochs/--batch-size/--lr`（默认=原版协议值 100/16/1e-4）与 `--dry-run`；与原版一致只存 last model（官方 ckpt 的产出惯例）。③ `--dry-run` 冒烟通过（GPU0）。④ 建议跑法：保持默认协议值与官方 ckpt 可比；训完用 §1.4（`--pt_weights` 指向 run 目录内 checkpoint）对照 §1.3a 的 89.5%。
- **D27 自训 A' 完成并纳入对比（2026-09-20，人工执行）**：`run_xfi_baseline.py --run-name A_xfi_original_b512`，产物 `xfi_baseline_runs/A_xfi_original_b512/checkpoint_2026-09-19_20:45:21.pth`；A 组重跑于 `jepa_eval_results/A_xfi/`。**协议备注**：人工实际用了 batch 512 + lr 1e-4（原版协议 batch 16），属协议变体但 macro 0.7162 与官方 ckpt 0.7207 仅差 0.5pp——复现达标。**三组核心阅读**：① A' vs A_off：复现校验（−0.5pp macro）✓；② **B' vs A'：主对比**——JEPA+微调 vs 原版全监督，macro −1.0pp、全模态 −1.4pp、WiFi-only **+3.8pp**；③ B vs C：表征增益下界（+45.4pp，D25）。B（纯探测）vs A' 不作方法级对比（协议不同：线性头 vs 全量监督），仅作参考。§6 表已加 A' 列与 B'−A' 差值列。
- **D28 性能提升第一轮：B' 配方修正 + few-shot 协议（人工确认范围与成功标准后实施，2026-09-20）**：背景——B' vs A' 落后 1.0pp，规划 agent（读仓库核实）发现 **B'−A' 混杂 4 个配方变量**：`utils.har_train` 实为 AdamW **wd=0.01（默认值）+ 恒定 lr（无调度器）+ 全量 15400 + last-model**，而 B' 是 backbone_lr 1e-5（几乎不动 JEPA 骨干）+ wd 0.05 + warmup/cosine + 14630 + best-by-val。实施：① `jepa_downstream.py` 支持 `finetune.schedule: none`（恒定 lr；注意 `warmup_epochs: 0` 在旧代码里会退化成纯 cosine 而非恒定）；② 两个配置变体 `eval_methods_warmstart.yaml`（backbone_lr 1e-4）与 `eval_methods_mirror.yaml`（对齐 A' 全部配方，唯一差异=JEPA 初始化）；③ few-shot 协议：`--label-fraction`（0.1/0.05/0.01）三脚本贯通——`jepa_pretrain.py::stratified_subset_indices`（同 seed 嵌套抽样）、下游在 val 划分后抽样（val/test 零泄漏）、`run_xfi_baseline.py` 用同一候选池（去 val）与 seed → **各方法见到完全相同的有标签样本**（lab10 = 每类 27 个、共 1485，冒烟确认 27/27）。④ 三项冒烟通过；人工 A' checkpoint（`A_xfi_original_b512`）未受影响。**实验矩阵与判定门**：R1.1 warmstart / R1.2 mirror（对照 A' macro 0.7162：≥0.7162 即"同配方更好初始化"成立并采纳为默认 finetune 配方；介于 0.7061-0.7162 补 lr 5e-5/3e-5 扫描；仍低则升级下一轮）+ few-shot 对（A_xfi_lab10 vs Bp_ft_lab10，预期 SSL 领先扩大）。下一轮备选（agent 已出方案）：跨模态辅助预测损失（EMA per-modality 目标 + 无参数 LN 锚尺度 + backbone 外的 aux 头）、WiFi keep 0.9→0.7 掩码表（B 探测 mmWave+RFID 塌陷的首要假设）、train+test 无标签预训练、300 epochs。

---

## 6. 阶段 2 对比实验结果（§5.4 交付，2026-09-19）

Test set（6600 样本）上的样本粒度精度；A/B/B'/C 定义见 §4.2，结果目录见 D25。

| 模态子集 | A_off 官方监督 | A' 自训(b512) | B JEPA+探测 | B' JEPA+微调 | C 随机+探测 | **B'−A'** | **B−C** |
|:--|:--|:--|:--|:--|:--|:--|:--|
| mmWave | **0.8402** | 0.8108 | 0.7947 | 0.8097 | 0.0174 | −0.1pp | +77.7pp |
| WiFi | 0.5606 | 0.5623 | 0.5880 | **0.6005** | 0.0394 | **+3.8pp** | +54.9pp |
| RFID | **0.4242** | 0.3917 | 0.3297 | 0.3738 | 0.2626 | −1.8pp | +6.7pp |
| mmWave+WiFi | 0.8820 | **0.8909** | 0.8655 | 0.8612 | 0.0409 | −3.0pp | +82.5pp |
| mmWave+RFID | **0.8630** | 0.8345 | 0.5702 | 0.8371 | 0.2688 | +0.3pp | +30.1pp |
| WiFi+RFID | 0.5800 | **0.6365** | 0.5329 | 0.5876 | 0.2855 | −4.9pp | +24.7pp |
| 全模态 | **0.8947** | 0.8870 | 0.7041 | 0.8730 | 0.2897 | −1.4pp | +41.4pp |
| **worst-subset** | **0.4242** | 0.3917 | 0.3297 | 0.3738 | 0.0174 | −1.8pp | +31.2pp |
| **macro 平均** | **0.7207** | 0.7162 | 0.6264 | 0.7061 | 0.1720 | **−1.0pp** | **+45.4pp** |

### §5.4 验收判据

1. 预训练损失稳定下降、无 NaN：✅（D18/D19；绝对 loss U 形已有解释，判据以解释方差为准，0 → 0.78）
2. z_tgt std 不塌缩：✅（0.14 → 0.94 平台，远离 0.1 警戒线；out_norm γ≈1.04 无尺度漂移）
3. B 显著优于 C（<2pp 视为失败）：✅ **macro +45.4pp**，全部 7 子集均为正（+6.7 ~ +82.5pp）
4. 弱模态子集提升 > 全模态提升：**部分成立**——WiFi-only +54.9pp > 全模态 +41.4pp ✅；RFID-only +6.7pp < +41.4pp ❌（C 组天花板效应，见 D25）

### 结论与备注

- **JEPA 预训练学到了可迁移的多模态表征**：同探测协议下 macro 领先随机初始化 45.4pp，且在全部子集为正（B−C 列）。
- **核心对比 B' vs A'（JEPA+微调 vs 原版全监督）**：macro **−1.0pp**（0.7061 vs 0.7162）、全模态 −1.4pp——JEPA 管线以无标签预训练达到接近全监督的性能；**WiFi-only 反超 +3.8pp**（0.6005 vs 0.5623），与"以 WiFi CSI 为核心模态"的动机吻合；原版在 mmWave+WiFi（+3.0pp）、WiFi+RFID（+4.9pp）组合上占优。
- **自训复现校验 A' vs A_off**：macro −0.5pp（0.7162 vs 0.7207），全模态 −0.8pp——自训复现了官方模型水平。⚠️ 协议备注：A' 实际用了 **batch 512 + lr 1e-4**（原版协议为 batch 16；run 名 `A_xfi_original_b512`，`args.yaml` 有记录），属协议变体，但复现质量达标；如需严格协议版可再跑 batch 16（~2-3 天，可选）。
- **B（纯探测）在含 RFID 的多模态子集上明显偏低**（mmWave+RFID 0.5702 < mmWave-only 0.7947）：冻结融合的表征对这些组合不是线性可分的，微调后恢复（0.8371）——线性探测低估了表征质量，符合预期。
- 口径：A'/B'/C 为 best/last 机制上线后运行（A' 为 ckpt 直接评估=last model，原版行为；B'/C=best-by-val）；B 与 A_off 为机制上线前运行（B=last-model 口径）。可选：用当前脚本重跑 B 以严格同口径（~1h）。
- 判据 4 的 RFID 项未过：C 在 RFID 系子集已有 26-29%（冻结 RFID 提取器特征经随机融合仍可部分线性读出），不是机会水平（1/55≈1.8%），提升空间本就有限。

---

## 7. 性能提升第一轮实验清单（2026-09-20 起，进行中）

目标与成功标准（方案见 D28 与 plans/clever-beaming-sundae.md）：**B' 追平 A'（macro ±1pp，A' 基准 0.7162 / worst 0.3917 / WiFi-only 0.5623）**，并产出 few-shot 10% 标签下的"原版 vs JEPA"对比。所有 run 遵守：单卡、先 `nvidia-smi`、`--run-name` 归档、统一评估器口径。

### 实验清单与状态

| ID | run 名 | 目的 | 关键参数 | 预计时长 | 状态 | macro / worst / all（回填） |
|:--|:--|:--|:--|:--|:--|:--|
| R1.1 | `Bp_ft_mirror` | B' 镜像 A' 配方：恒定 lr 1e-4 / wd 0.01 / 无 val / last-model，**唯一差异 = JEPA 初始化** | `--config configs/eval_methods_mirror.yaml --method jepa_finetune --pretrained .../epoch_100.pth` | ~2h | ✅ 完成 | **0.7171 / 0.4082 / 0.8888** |
| R1.2 | `Bp_ft_warmstart` | B' 热启动：backbone_lr 1e-4，其余同默认 B' 配方（wd 0.05/cosine/val 0.05/best-by-val） | `--config configs/eval_methods_warmstart.yaml --method jepa_finetune --pretrained .../epoch_100.pth` | ~2h | ✅ 完成 | 0.6801 / 0.3588 / 0.8812 |
| R2.1 | `A_xfi_lab10` | 原版 X-Fi @ 10% 标签从零训练（few-shot 对照；忠实协议 batch 16） | `run_xfi_baseline.py --label-fraction 0.1`（93 it/epoch） | ~30min | ✅ 完成（agent 补跑统一评估） | 0.5537 / 0.1718 / 0.7742 |
| R2.2 | `Bp_ft_lab10` | JEPA 预训练权重 @ 10% 标签微调（mirror 配方） | `jepa_downstream.py --method jepa_finetune --label-fraction 0.1 --config configs/eval_methods_mirror.yaml --pretrained .../epoch_100.pth` | ~20min | ✅ 完成 | 0.5578 / 0.1692 / 0.7873 |
| R2.3（可选） | `B_probe_lab10` | JEPA 表征 @ 10% 标签线性探测 | `--method jepa_linear_probe --label-fraction 0.1` | ~15min | 未跑 | — |
| R2.4（可选） | `C_probe_lab10` | 随机表征 @ 10% 标签线性探测（下界） | `--method random_init --label-fraction 0.1` | ~15min | 未跑 | — |
| R1.3/1.4（条件） | `Bp_ft_lr5e-5` / `Bp_ft_lr3e-5` | R1 判定门已由 R1.1 通过，未触发 | — | — | 取消 | — |

### 第二轮：跨模态辅助预测损失 + WiFi 0.7 掩码表（2026-09-21 新增，方案与实现见 D30）

| ID | run 名 | 目的 | 关键参数 | 预计时长 | 状态 | macro / worst / all（回填） |
|:--|:--|:--|:--|:--|:--|:--|
| R3.1 | `pretrain_aux_w07` | 预训练：辅助损失 λ0.5（预测缺失模态 EMA 投影特征）+ WiFi keep 0.7 | `jepa_pretrain.py --config configs/jepa_aux.yaml --run-name pretrain_aux_w07` | ~2h | ✅ 完成 | val_loss 0.0192 / val_expl_var 0.9634（主 SSL 指标略降，见 D31 归因）；aux_loss 0.637→0.329 持续下降 |
| R3.2 | `B_probe_aux` | 新表征探测（重点看 mmWave+RFID 是否恢复 ≥0.75） | `jepa_downstream.py --method jepa_linear_probe --pretrained .../pretrain_aux_w07/epoch_100.pth` | ~1h | ✅ 完成 | 0.6156 / 0.3494 / 0.6620 |
| R3.3 | `Bp_ft_mirror_aux` | 新表征 + mirror 配方微调（对照 A' 0.7162 / 0.3917） | `jepa_downstream.py --method jepa_finetune --config configs/eval_methods_mirror.yaml --pretrained .../pretrain_aux_w07/epoch_100.pth` | ~2h | ✅ 完成 | **0.7426 / 0.4141 / 0.8964** |
| R3.4（可选） | `pretrain_aux_w09` | 消融：辅助损失 + 原 WiFi keep 0.9（分离掩码表与辅助损失的贡献） | 同 R3.1 但改回 0.9 | ~2h | 未排期 | — |

### 第二轮判定结果（2026-09-22，详细分析见 D31）

| 模态子集 | A_off 官方 | A' 自训 | 第一轮 mirror | **R3.3 aux** | C 下界 | R3.3−A' |
|:--|:--|:--|:--|:--|:--|:--|
| mmWave | **0.8402** | 0.8108 | 0.8152 | 0.8309 | 0.0174 | +2.0pp |
| WiFi | 0.5606 | 0.5623 | 0.5561 | **0.6630** | 0.0394 | **+10.1pp** |
| RFID | **0.4242** | 0.3917 | 0.4082 | 0.4141 | 0.2626 | +2.2pp |
| mmWave+WiFi | 0.8820 | 0.8909 | 0.8773 | **0.8920** | 0.0409 | +1.0pp |
| mmWave+RFID | **0.8630** | 0.8345 | 0.8464 | 0.8426 | 0.2688 | +0.8pp |
| WiFi+RFID | 0.5800 | 0.6365 | 0.6282 | **0.6589** | 0.2855 | +2.2pp |
| 全模态 | 0.8947 | 0.8870 | 0.8888 | **0.8964** | 0.2897 | +0.9pp |
| **worst-subset** | **0.4242** | 0.3917 | 0.4082 | 0.4141 | 0.0174 | +2.2pp |
| **macro 平均** | 0.7207 | 0.7162 | 0.7171 | **0.7426** | 0.1720 | **+2.6pp** |

**总目标达成**：R3.3 macro 0.7426 超过 A'（+2.6pp）与 A_off（+2.2pp），全模态 0.8964 为全部组别最高；最大收益在 WiFi-only（+10.1pp）与 WiFi+RFID（vs A_off +7.9pp）——正是掩码表与辅助损失的直接靶点。剩余短板：worst-subset（RFID-only 0.4141）仍略低于 A_off（0.4242）。

### 第二轮完整命令（R3.1-R3.3 已按此执行，留档供复现；R3.4 为消融备选）

```bash
cd ~/dev/X-Fi/XRF55_HAR
# R3.1 预训练：辅助损失 λ0.5 + WiFi keep 0.7（~2h）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_pretrain.py \
    --config configs/jepa_aux.yaml --run-name pretrain_aux_w07
# R3.2 探测（~1h）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_linear_probe --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/pretrain_aux_w07/epoch_100.pth --run-name B_probe_aux
# R3.3 微调：mirror 配方（~2h）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_finetune --config configs/eval_methods_mirror.yaml \
    --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/pretrain_aux_w07/epoch_100.pth --run-name Bp_ft_mirror_aux
# R3.4（可选消融，未排期）：辅助损失 + 原 WiFi keep 0.9，分离两项改动的贡献（~2h）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_pretrain.py \
    --config configs/jepa_aux_w09.yaml --run-name pretrain_aux_w09
```

| 部分 | 含义 |
|:--|:--|
| `--config configs/jepa_aux.yaml` | 第二轮预训练变体：`aux_loss`（weight 0.5 / ramp_epochs 5 / normalize both）+ `mask.modality_keep_probs [0.5, 0.7, 0.5]`（WiFi 0.9→0.7）；其余同 `jepa_baseline.yaml`（batch 512 / lr 5e-4 / 100 epochs / EMA 0.996→1.0 / val_split 0.05） |
| `--config configs/eval_methods_mirror.yaml` | 第一轮胜出的微调配方（恒定 lr 1e-4 / wd 0.01 / 无 val 留出 / last-model，见 D28/D29） |
| `--pretrained .../pretrain_aux_w07/epoch_100.pth` | R3.1 产出的预训练权重（epoch_100 与 last 等价，与 D24 的甄别结论一致） |
| `--run-name` | 分别产出 `jepa_checkpoints/pretrain_aux_w07/`、`jepa_eval_results/{B_probe_aux, Bp_ft_mirror_aux}/`，产物互不覆盖 |
| 训练中监控 | TB/CSV 的 `Loss/aux_train_epoch` 应持续下降（实测 0.637→0.329，未收敛）；`Val/explained_var` 与主任务指标解耦（本轮 0.9634 < 基线 0.978，但下游 +2.6pp，见 D31——下游为准） |

### 第三轮：R4 均衡练习 + 时序块掩码（2026-09-27 新增，方案与实现见 D33）

针对导师意见①（各模态组合都要提升）的根因 ②（练习分布不均）与 ③（掩码无结构）：**子集 7 路轮巡**（每组合等频练习，替代 iid 抽取——keep_probs 在此配置下退役）+ **时序连续块掩码**（连续 4 token × 2 块 = 25%，替代均匀随机 token 掩码，JEPA-MSAC/WiFi-JEPA 手段）；保留辅助损失与 WiFi0.7 表被轮巡取代。

| ID | run 名 | 目的 | 关键参数 | 预计时长 | 状态 | macro / worst / all（回填） |
|:--|:--|:--|:--|:--|:--|:--|
| R4.1 | `pretrain_r4_balanced` | 预训练：均衡子集轮巡 + 时序块掩码 + aux | `jepa_pretrain.py --config configs/jepa_aux_r4.yaml --run-name pretrain_r4_balanced` | ~2h | ✅ 完成 | val_loss 0.0181 / expl_var 0.9653（与健康基线同形）；轮巡生效（freq_* 见 D35）；aux 0.640→0.309 |
| R4.2 | `B_probe_r4` | 探测：对照 R3.2（macro 0.6156），判定门 macro>0.6264 且 mmWave+RFID 恢复 | `jepa_downstream.py --method jepa_linear_probe --pretrained .../pretrain_r4_balanced/epoch_100.pth` | ~1h | ✅ 完成 | 0.6016 / 0.3489 / 0.6498 |
| R4.3 | `Bp_ft_mirror_r4` | 微调 mirror 配方：判定门 macro>0.7426（超 R3.3）且 7 子集全部 ≥ A' | `jepa_downstream.py --method jepa_finetune --config configs/eval_methods_mirror.yaml --pretrained .../pretrain_r4_balanced/epoch_100.pth` | ~2h | ✅ 完成 | **0.7410 / 0.4133 / 0.8930** |

### 第三轮判定结果（2026-09-28，详细分析见 D35）

| 模态子集 | A_off 官方 | A' 自训 | R3.3 aux（第二轮） | **R4.3 均衡+块掩码** | R4.3−A' | R4.3−A_off |
|:--|:--|:--|:--|:--|:--|:--|
| mmWave | **0.8402** | 0.8108 | 0.8309 | 0.8323 | +2.2pp | −0.8pp |
| WiFi | 0.5606 | 0.5623 | 0.6630 | **0.6606** | **+9.8pp** | **+10.0pp** |
| RFID | **0.4242** | 0.3917 | 0.4141 | 0.4133 | +2.2pp | −1.1pp |
| mmWave+WiFi | 0.8820 | 0.8909 | **0.8920** | 0.8870 | −0.4pp | +0.5pp |
| mmWave+RFID | **0.8630** | 0.8345 | 0.8426 | 0.8570 | +2.3pp | −0.6pp |
| WiFi+RFID | 0.5800 | 0.6365 | **0.6589** | 0.6435 | +0.7pp | **+6.4pp** |
| 全模态 | 0.8947 | 0.8870 | **0.8964** | 0.8930 | +0.6pp | −0.2pp |
| **worst-subset** | **0.4242** | 0.3917 | 0.4141 | 0.4133 | +2.2pp | −1.1pp |
| **macro 平均** | 0.7207 | 0.7162 | **0.7426** | 0.7410 | **+2.5pp** | **+2.0pp** |

**判定**：R4 = R3.3（macro 差 0.16pp，噪声内打平）——**判定门"macro>0.7426"未过，probe 门也未过（0.6016 < 0.6264；mmWave+RFID 0.5753 仍未恢复）**。两轮不同预训练配方收敛到同一平台（macro ~0.74），表明**"仅预训练融合层（12.4M）+ 同分布数据"的天花板已到**。轮巡与块掩码的价值：消除了练习不均的方差源（原则性保留为默认），但未带来额外性能。

### 第三轮完整命令（复制即用）

```bash
cd ~/dev/X-Fi/XRF55_HAR
# R4.1 预训练（~2h）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_pretrain.py \
    --config configs/jepa_aux_r4.yaml --run-name pretrain_r4_balanced
# R4.2 探测（~1h）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_linear_probe --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/pretrain_r4_balanced/epoch_100.pth --run-name B_probe_r4
# R4.3 微调 mirror 配方（~2h）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_finetune --config configs/eval_methods_mirror.yaml \
    --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/pretrain_r4_balanced/epoch_100.pth --run-name Bp_ft_mirror_r4
```

| 部分 | 含义 |
|:--|:--|
| `--config configs/jepa_aux_r4.yaml` | R4 预训练变体：`mask.subset_schedule: balanced`（7 路轮巡，每 epoch 内洗牌顺序；`modality_keep_probs` 在此模式下退役）+ `mask.token_mode: block`、`mask.block_len: 4`（连续 4 token × 2 块 = 25% 覆盖）+ 保留 `aux_loss`（λ0.5/ramp5/LN both） |
| 判定门 | R4.2：macro>0.6264 且 mmWave+RFID ≥0.75；R4.3：macro>0.7426 且 7 子集全部 ≥ A'（0.7162 基准）与 A_off（逐子集对照 §6 表） |
| 训练中监控 | CSV 的 `freq_*` 列应≈各 1/7（0.143）——这是轮巡生效的直接证据；`token_mask_rate` ≈0.25；aux 持续下降 |

### 第四轮：① 数据扩展（22000 语料）+ ② 微调步数预算（2026-09-27 已实现/配置，待跑）

| ID | run 名 | 目的 | 关键参数 | 预计时长 | 状态 | macro / worst / all（回填） |
|:--|:--|:--|:--|:--|:--|:--|
| R4.4 | `pretrain_aux_22000` | ① 数据扩展：R3.3 配方（aux+WiFi0.7）+ train+test 无标签语料 22000（+43%） | `jepa_pretrain.py --config configs/jepa_aux_22000.yaml --run-name pretrain_aux_22000` | ~2.9h | ✅ 完成 | val_loss 0.0142 / expl_var 0.9734（**优于 w07 的 0.0192/0.9634**——数据杠杆在 SSL 层亦生效） |
| R4.5 | `B_probe_aux22000` | 新语料表征探测 | `--method jepa_linear_probe --pretrained .../pretrain_aux_22000/epoch_100.pth` | ~1h | ✅ 完成 | **0.7251** / **0.5041** / 0.7509（探针门通过；vs 只用 train 语料的 0.6156 = **+11pp**） |
| R4.6 | `Bp_ft_mirror_aux22000` | 新语料 + mirror 微调：**总判定** vs R3.3（0.7426）与 A'（0.7162）/A_off（0.7207） | `--method jepa_finetune --config configs/eval_methods_mirror.yaml --pretrained .../pretrain_aux_22000/epoch_100.pth` | ~2h | ✅ 完成 | **0.7634 / 0.4386 / 0.8918** |
| R5.1 | `Bp_ft_mirror_b64` | ② 步数预算：mirror 配方 batch 512→64（3.1K→24.1K 步），检验 mmWave 系差距是否步数问题 | `--method jepa_finetune --config configs/eval_methods_b64mirror.yaml --pretrained .../pretrain_aux_w07/epoch_100.pth` | ~8h | ✅ 完成 | 0.7350 / 0.3965 / 0.8902 |

判定门：**R4.6 = 0.7634 ≥ 0.7426 → 通过（+2.1pp over R3.3）**；R4.5 探针门通过（0.7251 > 0.6264）；R5.1 步数假说**证实**（详见 D38）。

### 第四轮判定结果（2026-09-28，完整分析见 D38）

| 模态子集 | A_off 官方 | A' 自训 | R3.3 第二轮 | R5.1 b64(旧pretrain) | **R4.6 22000语料** | R4.6−A' | R4.6−A_off |
|:--|:--|:--|:--|:--|:--|:--|:--|
| mmWave | **0.8402** | 0.8108 | 0.8309 | 0.8170 | 0.8395 | +2.9pp | −0.1pp |
| WiFi | 0.5606 | 0.5623 | 0.6630 | 0.6677 | **0.7395** | **+17.7pp** | **+17.9pp** |
| RFID | 0.4242 | 0.3917 | 0.4141 | 0.3965 | **0.4386** | **+4.7pp** | +1.4pp |
| mmWave+WiFi | 0.8820 | 0.8909 | 0.8920 | 0.8998 | **0.9088** | +1.8pp | **+2.7pp** |
| mmWave+RFID | **0.8630** | 0.8345 | 0.8426 | 0.8042 | 0.8368 | +0.2pp | −2.6pp |
| WiFi+RFID | 0.5800 | 0.6365 | 0.6589 | 0.6698 | **0.6885** | **+5.0pp** | **+10.9pp** |
| 全模态 | **0.8947** | 0.8870 | **0.8964** | 0.8902 | 0.8918 | +0.5pp | −0.3pp |
| **worst-subset** | 0.4242 | 0.3917 | 0.4141 | 0.3965 | **0.4386** | **+4.7pp** | **+1.4pp** |
| **macro 平均** | 0.7207 | 0.7162 | 0.7426 | 0.7350 | **0.7634** | **+4.7pp** | **+4.3pp** |

**总目标复核**：vs A' = **7/7 子集全胜**（首次全扫描）；vs A_off = 4 胜（WiFi +17.9 / WiFi+RFID +10.9 / mmWave+WiFi +2.7 / RFID +1.4）2 平（mmWave −0.1 / 全模态 −0.3）1 负（mmWave+RFID −2.6）；**worst-subset 0.4386 首次超过 A_off（0.4242）——最后一块短板（RFID-only）已攻克**。macro 0.7634 创全部组别新高。

### 第五轮（组合实验）：两个 winning 因子尚未合并

R4.6（22000 语料 + b512/3.1K 步）与 R5.1（旧语料 + b64/24.1K 步）各自验证了一个因子；**合并 run** 是当前最直接的增量来源：

| ID | run 名 | 组合 | 预计时长 | 状态 |
|:--|:--|:--|:--|:--|
| R5.2 | `Bp_ft_mirror_b64_aux22000` | `--config configs/eval_methods_b64mirror.yaml --pretrained ./jepa_checkpoints/pretrain_aux_22000/epoch_100.pth --run-name Bp_ft_mirror_b64_aux22000`（其余同 §7 第四轮命令块） | ~8h | ✅ 完成 |

### 第五轮判定结果（2026-09-29，分析见 D39）

| | macro | worst | all | WiFi | mmWave+RFID |
|:--|:--|:--|:--|:--|:--|
| R4.6（22000 语料 + b512/3.1K 步） | **0.7634** | **0.4386** | **0.8918** | **0.7395** | **0.8368** |
| R5.2（22000 语料 + b64/24.1K 步） | 0.7266 | 0.3991 | 0.8645 | 0.6889 | 0.7818 |
| R5.1（旧语料 + b64/24.1K 步） | 0.7350 | 0.3965 | 0.8902 | 0.6677 | 0.8042 |

**判定：两因子不可加——R5.2 比两个单因子都差（vs R4.6 −3.7pp、vs R5.1 −0.8pp），R4.6 仍是冠军。** 机理（D39）：24.1K 步的持续 CE 适配会**侵蚀** 22000-aux 表征的结构（类灾难性遗忘），而对旧表征反而有益——步数预算的"最优值"依赖于预训练表征的丰富度，不是越大越好。b64 路线就此证伪封存。

### 第四轮完整命令（复制即用）

```bash
cd ~/dev/X-Fi/XRF55_HAR
# ① 数据扩展
# R4.4
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_pretrain.py \
    --config configs/jepa_aux_22000.yaml --run-name pretrain_aux_22000
# R4.5
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_linear_probe --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/pretrain_aux_22000/epoch_100.pth --run-name B_probe_aux22000
# R4.6
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_finetune --config configs/eval_methods_mirror.yaml \
    --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/pretrain_aux_22000/epoch_100.pth --run-name Bp_ft_mirror_aux22000
# ② R5.1 步数预算（~8h，可与 ① 的下游并行跑另一张卡）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_finetune --config configs/eval_methods_b64mirror.yaml \
    --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/20260918_135302_b512_lr5e-4_100ep/epoch_100.pth --run-name Bp_ft_mirror_b64
# R5.2 Bp_ft_mirror_b64_aux22000
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_finetune --config configs/eval_methods_b64mirror.yaml \
    --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/pretrain_aux_22000/epoch_100.pth --run-name Bp_ft_mirror_b64_aux22000
```

| 部分 | 含义 |
|:--|:--|
| `configs/jepa_aux_22000.yaml` | ① 的预训练变体：R3.3 配方（aux + keep [0.5,0.7,0.5]）+ `data.include_test_split: true`（corpus 21230 train / 770 val，val 仅从 train 部分划）；**协议披露**：test 输入无标签参与预训练，写论文时注明 |
| `configs/eval_methods_b64mirror.yaml` | ② 的微调变体：mirror 配方 + `data.train_batch_size: 64`（步数 3.1K→24.1K） |
| `--pretrained`（②） | 步数实验的初始化用**原 R3.3 同款预训练权重**（20260918 归档 run），保证与 R3.3/Bp_ft_mirror 只差 batch——单变量对照 |

## 8. R6/R7 计划（2026-09-27，本轮只计划、不改码——人工指示）

### 8.1 R6：从论文照片复原 4 个 Scene 的 floorplan（可行性调查结论）

> **范围修正（2026-09-27 人工指示）**：floorplan = 房间**平面图**（非 3D 模型），只含**墙、柱**等房间结构，**不含家具**；设备布局只关注**收集 CSI 的设备（WiFi TX/RX Intel 5300）**，其他模态设备不管；**只关注平面位置，不含高度**。此修正大幅简化复原：设备布局 = "矩形感知区四角的 4 台 Intel 5300 位置 + 朝向"（论文 §3.1：1 TX + 3 RX 位于矩形四角，笔记本高 1.2m 的高度信息弃用），Scene 3 照片的红色标注含笔记本间距离 → 矩形边长可直接恢复。房间多边形只描墙体与立柱（Scene 4 有立柱），跳过衣柜/窗帘等家具。



**信息盘点（读 3643543.pdf 实测）**：Fig. 2（p21:6）为 4 张场景照片（含设备标签：mmWave 雷达/WiFi TX+RX/RFID 天线/RIS 128×128 面板）；图注与 §3.1 明确两点关键事实——**① 设备相对摆放与朝向跨 4 个场景保持一致；② 相对摆放（设备间距离）在 Scene 3 照片上用红色标注**。此外论文给出设备高度（WiFi 笔记本 1.2m、RFID 天线-标签阵 40cm）。Scene 4 有立柱，Scene 1 有衣柜/窗帘等家具（房间外壳差异的主体）。

**可行性结论**：
- ✅ **设备布局图（场景先验通道最需要的部分）——高置信可行**：以 Scene 3 的距离标注为约束做三角化/MDS，重建设备 2D 相对坐标 + 朝向；由于布局跨场景一致，Scene 3 的标定可直接服务 4 个场景；
- ⚠️ **房间外壳（墙体多边形）——中置信可行**：从照片手绘近似多边形（单视角、广角畸变、无绝对尺度 → 误差 ±0.5~1m）；以 Scene 3 标定比例 + 门/窗/立柱做参照可收敛到"布局指纹"级别；
- ❌ **精确建筑级按比例 floorplan——不可行**（照片无法提供全屋尺度标定）。

**复原方法（建议流程）**：
1. Scene 3 照片提取红色距离标注 → 以一台 mmWave 雷达为原点，MDS/最小二乘三角化全部设备 2D 坐标 + 朝向（**共享布局**，一次重建四场景通用）；
2. 四张照片手绘房间多边形（含立柱/家具/门窗），以第 1 步的比例标定对齐 → 4 份近似 floorplan（矢量：墙体线段列表）；
3. 产出格式：每场景 JSON `{room_polygon: [...], devices: [{type, xy, yaw}]}`；编码方案 A=64×64 占用/语义栅格 + 设备位置热图 → 小 CNN；方案 B=多边形+设备坐标 → 坐标 MLP/点云编码器（JEPAREADME §8-1 的预留接口：场景先验作为第 4 模态走同一 projector→X_Fusion 通路）。

**工作量**：人工手绘+标注 ~0.5-1 天；编码器实现 1-2 天。

**实验设计要点（成色保障）**：必须对照 **one-hot scene-id 基线**（4 类，零成本）——若 floorplan 先验不显著优于 one-hot，说明模型只在做场景查表，创新点不成立；另做 leave-one-scene-out 与布局扰动鲁棒性实验。风险评估：几何误差 ±0.5m 对"场景指纹"用途可接受，对精确定位类任务不可接受。

### 8.2 R7：MM-Fi 多数据集/多任务下游评测

> **M2 格式审计结果（2026-09-27 完成，数据已链接 `data/MMFi_Dataset -> /mnt/DataDrive164/wr/MMFi_Dataset`）**：结构 = E01-E04 环境 × S01-S10 受试者 × A01-A27 动作 × 每动作一段记录（实测 E01/S02/A14 为 297 帧）× 逐帧文件。**WiFi CSI**：每帧 `.mat` 含 `CSIamp (3, 114, 10)` + `CSIphase (3, 114, 10)` float64——3 天线 ✓（与 XRF55 天线数一致）但 **114 子载波 × 10 包**，与 Intel 5300 的 270 通道（30 子载波）**不同构**，需输入适配层（如包平均 + 114→30 子载波重采样，或 1×1 Conv 342→270 通道适配）；**mmWave**：每帧 `.bin` 仅 920 字节的 TI 原始 ADC（IWR6843 与 XRF55 同款雷达但采集配置不同）——需 MM-Fi 官方预处理流程重建 Range-Doppler/Angle 图再重采样到 (17,256,128)，工作量大于 WiFi 路径；**标签红利**：`ground_truth.npy (297, 17, 3)` 为逐帧 17 关键点 3D 人体骨架（Kinect）——**多任务扩展（HPE）的数据是现成的**，验证了 §8.2 原判断。帧级 vs XRF55 样本级（1 秒切片）的时序聚合策略需设计（均匀帧池化 / 滑窗 + 投票）。


**重要事实修正**：XRF55 论文 Table 1（p21:4）记录 **MM-Fi 数据集本身包含 Wi-Fi CSI**（模态：WiFi/mmWave/RGB+D/LiDAR，40 subjects）——此前"MM-Fi 无 WiFi 模态"的判断只对 X-Fi 官方仓库的**代码**成立（MMFi_HAR/MMFi_HPE 无 WiFi 分支），对**数据集**不成立。⇒ 多数据集 WiFi 评测可行，且能保留我们最关心的 WiFi 通道。

**方案（分里程碑）**：
- M1 数据获取（人工）：MM-Fi 官方 GitHub（ybhbingo/MMFi_dataset）按模态/任务下载子集（全集大；先下 WiFi CSI + mmWave + 动作标签）；
- M2 格式审计（关键风险）：核对 MM-Fi 的 WiFi CSI 设备/协议/维度（MM-Fi 论文与 XRF55 的 Intel 5300 30 子载波是否同构）与 mmWave 数据布局（XRF55 为 (17,256,128) 距离-多普勒/角度拼接图；MM-Fi 若为原始 ADC/其他 FFT 布局则不兼容，需重预处理或放弃 mmWave 只做 WiFi）；
- M3 新加载器：`MMFi_Dataset.py`（新文件，镜像 `XRF55_Dataset` 接口；**不改动** XRF55_Dataset.py）；类空间 MM-Fi HAR = 27 类 → `classification_Head(512, 27)`；
- M4 评测协议（两档）：① **迁移探测**——冻结全部，只训头（检验跨数据集表征迁移，JEPA 的主战场）；② **微调**——projector+X_Fusion+头（mirror 配方）；对照组 = 原版 X-Fi 同数据同预算训练（scratch 对照）；
- M5 判定：JEPA 初始化 vs scratch 在 MM-Fi 上的宏平均/逐子集差；预期 WiFi 子集优势最大（XRF55 预训练已含 WiFi 表征）；
- M6 多任务扩展（后续）：MM-Fi 支持 HPE/定位等，README §7-4 的任务头并列接口可承接。

**风险**：WiFi 设备/协议差异（Intel 5300 vs MM-Fi 所用网卡）导致 CSI 不可直接同构——若差异大，退化为"仅 mmWave 跨数据集"或需域自适应；MM-Fi 受试者划分协议（S1 测试）需遵循其论文。

### 8.3 待人工决策

① R6 手绘标注是否开工（~0.5-1 天人工）；② R7 M1 数据下载是否启动；③ 第四轮（§7）与 R6/R7 的执行顺序。

### 判定门

1. **R1 门**（对照 A' macro 0.7162）：**R1.1 mirror = 0.7171 ≥ 0.7162 → 通过**（worst +1.7pp、mmWave+RFID +1.2pp；幅度在噪声边缘但方向一致）。**采纳 mirror 配方为后续 finetune 默认**。R1.2 为否定性结果：wd 0.05 + cosine 在 lr 1e-4 下**损害**预训练特征（WiFi 0.4108、best-by-val 停在 epoch 12/100）——JEPA 初始化的微调对配方敏感，恒定低 wd 是正确配方。
2. **R2 门**：`Bp_ft_lab10` vs `A_xfi_lab10` = macro +0.4pp、all +1.3pp、worst −0.3pp——**JEPA 仅微弱领先，未出现 SSL 预期的大幅优势**（两侧标签样本相同，已核实）。归因见 D29。

### 完整命令（复制即用；`<卡N>` 先 nvidia-smi 挑空闲卡）

```bash
cd ~/dev/X-Fi/XRF55_HAR
# R1.1 / R1.2（双卡并行）
CUDA_VISIBLE_DEVICES=<卡1> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --config configs/eval_methods_mirror.yaml --method jepa_finetune \
    --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/20260918_135302_b512_lr5e-4_100ep/epoch_100.pth --run-name Bp_ft_mirror
CUDA_VISIBLE_DEVICES=<卡2> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --config configs/eval_methods_warmstart.yaml --method jepa_finetune \
    --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/20260918_135302_b512_lr5e-4_100ep/epoch_100.pth --run-name Bp_ft_warmstart
# R2.1（第三张卡）
CUDA_VISIBLE_DEVICES=<卡3> conda run -n xfi --no-capture-output python run_xfi_baseline.py \
    --label-fraction 0.1 --run-name A_xfi_lab10
# R2.2（等卡1空出）
CUDA_VISIBLE_DEVICES=<卡1> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_finetune --label-fraction 0.1 --config configs/eval_methods_mirror.yaml \
    --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/20260918_135302_b512_lr5e-4_100ep/epoch_100.pth --run-name Bp_ft_lab10
```

### 结果回填约定

每个 run 产出 `jepa_eval_results/<run名>/results.json`（headline `accuracy` = best-by-val；mirror 变体无 val 时为 last-model，JSON 的 `headline` 字段会注明）。跑完把 run 目录名发给 agent，或直接把 macro/worst/all 三格填进上表；全部完成后由 agent 汇总升级 §6/§7 对比表并写 D29 结论。
- **D29 性能提升第一轮结果与结论（2026-09-21，人工执行，结果目录 `jepa_eval_results/{Bp_ft_mirror, Bp_ft_warmstart, Bp_ft_lab10, A_xfi_lab10}`）**：
  - **R1（全标签）判定门通过**：R1.1 mirror（JEPA 初始化 + A' 配方）macro **0.7171 ≥ A' 0.7162**（worst 0.4082 vs 0.3917、mmWave+RFID 0.8464 vs 0.8345），"同配方、更好初始化"方向成立但幅度在噪声边缘；**采纳 mirror 配方为默认 finetune 配方**。R1.2 warmstart（同为 lr 1e-4 但 wd 0.05 + cosine + best-by-val）macro 跌至 0.6801、WiFi 0.4108、val 最优停在 epoch 12/100——**否定性结果：预训练特征对微调配方敏感，高 wd + 余弦调度会侵蚀 JEPA 表征；恒定 lr + 低 wd（A' 式配方）才是正确配对**。这也解释了最初 Bp_ft_ep100（lr 1e-5）落后的原因：不是 JEPA 表征差，而是适应预算不对等。
  - **R2（10% 标签 few-shot）**：Bp_ft_lab10 macro 0.5578 vs A_xfi_lab10 0.5537（+0.4pp）、all +1.3pp、worst −0.3pp——**JEPA 仅微弱领先，SSL 大幅优势未出现**。两侧有标签样本完全一致（同池同 seed 已核实）。归因分析：① 本架构中真正携带学习的是**作者预训练的冻结 extractor**（20.55M/32.94M），A/B 两组共享——原版"从零训练"实为"冻结特征上训练融合层"，并非真正的冷启动；JEPA 只额外预训练了 12.4M 的融合层；② 预训练语料与微调数据同分布同量，无数据杠杆；③ 1485 个有标签样本对 12.4M 融合层的适配已足够充分。两侧 WiFi-only 一致塌陷至 ~17%（全标签时 55-60%）——**WiFi CSI 在低标签下最脆弱**，是下轮改进的首要靶点。
  - **下一轮建议**（按优先级，方案已在 D28 备案）：① 跨模态辅助预测损失 + WiFi keep 0.9→0.7 掩码表（同时针对融合层表征质量与 WiFi 脆弱性，预训练 ~2h/次）；② 预训练数据扩展（train+test 无标签 22000）；③ 若仍无突破，考虑部分解冻 extractor 末层（架构偏离，需人工决策）；④ few-shot 曲线补 1%/5% 两点（探针口径，~1h）以完整刻画标签效率。
  - **状态更新（2026-09-23）**：① 已完成（D30/D31 即其结果）；② 数据扩展——fork 会话曾认领，**后经其用户指示取消认领、归还待办池**（其分支转产小组会汇报文档，jepa_pretrain.py 未被其改动）；③④ 待人工决策。
- **D30 第二轮实现：跨模态辅助预测损失 + WiFi 0.7 掩码表（2026-09-21，人工批准实施）**：动机——D29 表明 JEPA 只预训练了 12.4M 融合层且"无 WiFi 聚合"能力缺失（B 探测 mmWave+RFID 塌陷、双侧 WiFi-only 低标签塌至 17%）。实现：① `linear_projector.forward_per_modality`（`forward` 零改动）；② `EMATargetEncoder.forward_with_parts`（**与 forward 数值等价已断言 allclose**，parts 原本就在 forward 内部计算后被丢弃——零额外抽取成本）；③ `AuxModalityHeads`：3×Linear(512,512)（~0.79M），**有意用线性头**——目标是"聚合表征可被线性解码出缺失模态特征"，与线性探测评测同构，且头难以替代表征作弊；放在 backbone/EMA 之外 → `online_state/ema_state` 键零变化（已验证新 ckpt 下游 strict 加载 OK），checkpoint 新增顶层 `aux_state`；④ 损失：对 context 中**缺席**模态，SmoothL1(aux_m(z_hat), LN(ema_parts[m]))，目标与预测都过**无参数 LayerNorm**（无 affine → 不进 EMA、结构上免疫 D17 尺度正反馈）；λ=0.5 线性 ramp 5 epochs；~17.5% 全模态 batch 无辅助项；⑤ 掩码表 [0.5, **0.7**, 0.5]：WiFi 缺席 batch 从 10%→30%，同时加密辅助信号；⑥ CSV/TB 增 `aux_loss` 列；`--resume` 对旧 ckpt 容忍缺失 `aux_state`。冒烟：aux 0.642（有限、量级合理）、val 流程正常、config 变体 `configs/jepa_aux.yaml`（λ0.5/ramp5/LN both/WiFi0.7）。实验行见 §7 第二轮表；判定门：探测恢复 mmWave+RFID ≥0.75、微调 ≥A' 且 worst >0.4082。
- **D31 第二轮结果与结论（2026-09-22，人工执行，结果目录 `jepa_checkpoints/pretrain_aux_w07`、`jepa_eval_results/{B_probe_aux, Bp_ft_mirror_aux}`）**：
  - **总目标达成：JEPA 首次总体超过原版 X-Fi**。R3.3（辅助损失+WiFi0.7 预训练 → mirror 微调）macro **0.7426**，超 A' +2.6pp、超 A_off +2.2pp；全模态 **0.8964** 为全部组别历史最高；7 子集中 6 个超过 A'、5 个超过 A_off。最大收益 WiFi-only **0.6630**（vs A' +10.1pp、vs A_off +10.2pp）与 WiFi+RFID 0.6589（vs A_off +7.9pp）——与两项改动的靶点（WiFi 脆弱性、缺失模态推断）精确对应。
  - **判定门一过一不过，且解耦有信息量**：R3.3 门过（macro/worst 双达标）；R3.2 探测门未过（0.6156 < 0.6264，mmWave+RFID 0.5585 未恢复）——辅助损失塑造的是"微调后可利用"的跨模态结构而非线性可读结构，probe 与 finetune 解耦（probe −1.1pp、finetune +2.6pp）。含义：评测 JEPA 预训练价值应以微调为准，线性探测会低估（与 §6 备注一致）。
  - **主 SSL 指标略降但下游更优**：R3.1 的 val_loss 0.0192 / expl_var 0.9634 弱于基线 run 的 0.0117 / 0.978——辅助目标占用了部分表征容量；但换来的跨模态结构在微调后净收益 +2.6pp。"SSL 验证指标更好 ≠ 下游更好"，后续判定以下游为准、SSL 指标仅作健康监控。aux_loss 0.637→0.329 仍在下降（未收敛，加长训练或仍有空间）。
  - **剩余短板与下轮候选**：① worst-subset（RFID-only 0.4141）仍低于 A_off 0.4242——RFID 是最后未攻克的子集；② R3.4 消融（aux+w0.9）分离掩码表与辅助损失的贡献；③ 数据扩展（train+test 22000，~2.9h）；④ aux λ 扫描（1.0）或 aux 收敛后加长预训练。均未排期，等人工决策。
- **D32 导师反馈与改进路线图（2026-09-23，小组会）**：导师三点意见——① R3.3 相比原版增益不够（期望**各任务、各模态组合全面提升**，目前仅特定组合有优势）；② 基础模型需**多任务/多数据集**评价（目前仅 XRF55 HAR）；③ **floorplan 未引入**（创新点之一，后续工作）。参考论文与可借鉴点映射：CSI-JEPA（信道变化强度**感知掩码**；冻结+轻量适配器 7 任务 +10.64pp/标签节省 98%）；WiFi-JEPA（**整链路结构化掩码**迫跨链路推理；其"视觉原生 SSL 目标不及从零训练"的反例与我们观察一致）；JEPA-MSAC（统一词元空间 + **时序块掩码**；冻结骨干+轻量头多任务）；LatentWave（**逐通道 patch + 随机通道采样**；反对低层重建目标）；WWM/WirelessJEPA 已排除（点云射线追踪/原始 IQ）。**根因分析**（为什么未全面胜出）：① 预训练的"练习分布"不均衡——模态子集按 iid 采样，组合练习次数方差大，部分组合欠训练；② 掩码无结构信息——均匀随机 token 掩码 + 固定模态概率，未利用 CSI 时序结构与信道信息量（论文的核心手段）；③ 步数预算不对等——A_off 为 batch16×100ep=96K 步，我们 batch512=3.1K 步，mmWave 系子集的劣势与 A'（同为 b512）一致，提示步数因素；④ 数据无杠杆——预训练语料=训练集本身；⑤ 评价维度单一（仅 HAR 全标签）。**分轮路线**：R4 均衡练习+结构化掩码（子集分层轮巡替代 iid、时序块掩码、保留 aux）→ R5 微调步数预算（batch 64/16 mirror）+ 适配器对照 → R6 floorplan/场景先验通道（JEPAREADME §8-1 预留接口，创新点）→ R7 标签效率曲线（1%/5%/10%/25%）与多任务扩展（顾问意见②的正面回应）。
- **D33 第三轮实现：R4 均衡练习 + 时序块掩码（2026-09-27，人工批准"一项一项来做"）**：针对 D32 根因 ②③。① `mask.subset_schedule: balanced`——子集 7 路轮巡（每 epoch 内 mask_rng 洗牌顺序，batch i 取 `SUBSET_BOOLS[cycle_order[i % 7]]`），**各组合等频练习**（替代 iid 抽取，`modality_keep_probs` 在此模式退役）；② `mask.token_mode: block` + `block_len: 4`——连续 4 token × 2 块（round(32×0.25/4)=2 块，不重叠起点）替代均匀 iid token 掩码（JEPA-MSAC 时序块 / WiFi-JEPA 结构化掩码手段），块起点 `mask_rng.permutation(29)[:2]`；③ aux 损失保留（均衡轮巡使每个缺席模态的辅助目标获得等频练习——与轮巡协同）。**人工决策记录**：R4 先行、R5 等 R4 结果；**R6 受阻——XRF55 未提供 floorplan**（数据事实，已核实），floorplan 式场景先验不可行，场景 id 版先验存疑待议；**R7 重心改定义为"在多样的数据集和/或多样的任务上做下游微调"**（目前仅 XRF55+HAR，不满足基础模型评价——需新数据/新任务获取决策，如 XRF55 定位任务需位置标签核实）。冒烟（3+3 batch × 2 epoch）：轮巡频率每组合 33-67%（6 batch/7 组合的预期分布）、块掩码 rate 0.237≈0.25、aux 0.640 正常。实验行见 §7 第三轮表 + 完整命令。
- **D34 checkpoint 选择分析：为什么下游用 epoch_100 而非 best_val.pth（2026-09-27，人工提问触发）**：人工问为何命令都用 epoch_100。用 pretrain_aux_w07 的数据回答——**SSL 验证指标存在"选择偏向低信息量检查点"的缺陷**：val_loss 于 ep13 最低（0.00715）、val_expl_var 于 ep13 最高（0.9858），best_val.pth 因此记录的是 ep12/13 权重；但同期 z_tgt 跨样本 std 仅 ~0.19（ep100 为 0.91）——低 val loss = 表征"容易预测"= 跨样本信息量低，而下游判别力恰恰需要跨样本信息。R3.3 从 ep100 出发取得 +2.6pp，佐证末段丰富表征才是正确选择（EMA momentum→1.0，末段编码器最平滑收敛）。**结论：① 下游默认 epoch_100（= last.pth）；② best_val.pth 降级为诊断产出（记录"表征何时最可预测"，不是推荐检查点）；③ 可选实证（~1h）：对 ep12 的 best_val 跑探针对比 ep100（预期明显更差）。**待办池新增：checkpoint 选择判据修正（如 val loss + 跨样本 std 组合，或小探针选点）。另：20260918 归档 run 无 best_val 机制，D24 事后甄别即为其 epoch_100 的依据——与本次结论一致。
- **D35 第三轮结果与结论（2026-09-28，人工执行，结果目录 `jepa_checkpoints/pretrain_r4_balanced`、`jepa_eval_results/{B_probe_r4, Bp_ft_mirror_r4}`）**：
  - **机制验证**：轮巡生效——7 子集抽取严格等频（freq 列恒定，如 mmWave+RFID 恒 0.276/0.31，all 恒 0.138-0.172）；块掩码 rate 0.237≈0.25；无塌缩（z_tgt std 0.19→0.90）；主 SSL val 曲线同形（min 0.00775@ep9 → 0.0181@ep100，D34 的选点问题在 R4 依旧存在）。
  - **判定门**：R4.3 macro 0.7410 vs 门 0.7426——**未过，但与 R3.3 打平（−0.16pp，噪声内）**；6/7 子集 ≥ A'（mmWave+WiFi −0.4pp 为唯一例外）。probe 门未过（0.6016 < 0.6264，mmWave+RFID 0.5753）。
  - **核心结论：天花板到达**。两轮独立配方（R3.3 aux+wifi0.7 vs R4 轮巡+块掩码）微调后 macro 收敛于 0.741-0.743、probe 收敛于 0.60-0.62——**"仅预训练融合层（12.4M 参数）+ 同分布 15400 样本"这一设定的性能上限已到**。轮巡与块掩码按设计工作（消除练习不均、结构化掩码）但未转化为增量，说明信息瓶颈不在掩码策略，而在：① 可学习的参数盘子太小（extractor 20.55M 冻结）；② 数据无杠杆（预训练语料 = 训练集）。
  - **对导师意见①的现状回答**：R4.3 vs A' = 全 7 子集中 6 个领先（macro +2.5pp）；vs A_off = macro +2.0pp，WiFi 系大幅领先（+10.0/+6.4pp），mmWave 系与 RFID 系仍小幅落后（−0.6 ~ −1.1pp）——"部分组合有优势、部分组合略差"的格局未变。
  - **下一轮候选（等人工决策，均需新代码或新数据）**：① 数据扩展——train+test 无标签 22000（方案在 D28/D31 备案，未实现）；② 部分解冻 extractor 末层微调（架构偏离协议，需人工拍板）；③ R3.4 消融（配置/命令已就绪）；④ few-shot 曲线补 1%/5%（探针口径 ~1h）；⑤ 微调步数预算实验（batch 64 mirror，~8h，检验 mmWave 系差距是否步数问题——A_off 96K 步 vs 我们 3.1K 步）。
- **D36 第四轮实现 + R6/R7 计划（2026-09-27，人工批准"①+② 并行，R6/R7 只计划"）**：① **数据扩展已实现并冒烟通过**：`jepa_pretrain.py` 新增 `data.include_test_split`（ConcatDataset，索引空间 train[0,15400)+test[15400,22000)），**val 始终只从 train 部分划**（test 数据不触碰 val/test 标签语义）；冒烟实测 corpus 21230 train / 770 val，aux 块正常；协议披露已写进日志行与 config 注释（test 输入无标签参与预训练）。变体 `configs/jepa_aux_22000.yaml`（R3.3 配方 + 22000 语料，单变量对照 R3.1）。② **步数预算实验配置**：`configs/eval_methods_b64mirror.yaml`（mirror 配方 + batch 512→64，步数 3.1K→24.1K，单变量对照 Bp_ft_mirror 与 A_off 的 96K 步）。第四轮实验表与完整命令见 §7（R4.4-R4.6 + R5.1）。**R6 调查结论**（读 3643543.pdf）：Fig.2 四场景照片 + Scene 3 红色相对距离标注 + 图注"设备相对摆放跨场景一致"——设备布局图高置信可复原（MDS/三角化），房间外壳中置信（手绘近似 ±0.5-1m），精确建筑级不可行；**但场景先验通道需要的正是"设备布局 + 粗房间指纹"，可行性成立**；方案/编码/实验设计（含 one-hot 对照防"场景查表"退化）见 §8.1；前置工作为人工手绘标注 ~0.5-1 天。**R7 计划**（§8.2）：重要事实修正——XRF55 论文 Table 1 记录 **MM-Fi 含 WiFi CSI**（此前"MM-Fi 无 WiFi"仅对 X-Fi 官方仓库代码成立）；六里程碑方案（M1 下载→M2 格式审计→M3 加载器→M4 两档协议→M5 判定→M6 多任务）；关键风险 = WiFi 设备/协议差异与 mmWave 数据布局。§8.3 列了三个待人工决策点。
- **D37 R6 范围修正 + R7 审计完成（2026-09-27，人工指示）**：① **R6 范围收窄**（人工指示）：floorplan = 2D 平面图（墙+柱，无家具）；设备布局只含 CSI 收集设备（WiFi TX/RX Intel 5300，矩形四角 4 台）、只记平面位置。简化后设备布局先验 = "感知矩形四角 + 朝向"（Scene 3 标注直接给出边长），复原难度进一步下降。② **R7 M2 审计完成**（数据已链接 `data/MMFi_Dataset -> /mnt/DataDrive164/wr/MMFi_Dataset`）：结构 E01-E04 × S01-S10 × A01-A27 × 逐帧文件；WiFi CSI 每帧 `.mat` = `CSIamp/CSIphase (3,114,10)`——**3 天线一致但 114 子载波×10 包，与 Intel 5300（30 子载波）不同构**，需输入适配（包平均+子载波重采样或 342→270 Conv）；mmWave 每帧 `.bin` 920 字节 TI 原始 ADC（IWR6843 同款雷达、不同采集配置）→ 需官方预处理重建热图后重采样，工作量大于 WiFi 路径；**ground_truth.npy (297,17,3) = 逐帧 17 关键点 3D 骨架** → HPE 多任务数据现成。③ R7 里程碑更新：M1/M2 完成；M3 加载器 + 时序聚合策略（帧池化/滑窗）为下一步实现项（等人工下令）；M4 协议两档不变。
- **D38 第四轮结果与结论（2026-09-28，人工执行，结果目录 `jepa_checkpoints/pretrain_aux_22000`、`jepa_eval_results/{B_probe_aux22000, Bp_ft_mirror_aux22000, Bp_ft_mirror_b64}`）**：
  - **① 数据杠杆证实（本轮最大收益）**：22000 语料使 SSL 验证指标本身改善（0.0142/0.9734 优于 train-only 的 0.0192/0.9634），下游三处跳变——probe macro 0.6156→**0.7251**（+11pp，探针门首次通过）；微调 macro 0.7426→**0.7634**；**vs A' 7/7 子集全胜**、vs A_off 4胜2平1负、**worst-subset 0.4386 首次超过 A_off（RFID-only 短板攻克）**。WiFi-only **0.7395**（vs A_off +17.9pp）创单子集最大领先。
  - **② 步数假说证实（作为混杂因子）**：同预训练同配方，batch 512→64（步数 ×8）使 macro 0.7171→0.7350（+1.8pp）、WiFi 0.5561→0.6677（+11.2pp）——**此前所有微调数字都被 3.1K 步的低适应预算压低了**（含 D25-D27 的 B' 系列）。但 mmWave vs A_off 仍 −2.3pp（24K 步未完全追平 96K 步）→ mmWave 的剩余差距 = 步数 + 其他因素（可能含 batch 统计量效应）。
  - **两个因子的量级**：数据缩放 +2.1pp > 步数 +1.8pp（各自相对控制组），且**尚未合并**——R5.2（aux22000 预训练 + b64 微调）已排入 §7 第五轮，预期 ≥0.76。
  - **mmWave+RFID 仍是唯一未过的子集**（R4.6 0.8368 vs A_off 0.8630，−2.6pp；且 b64 反而降到 0.8042）——该组合对步数负敏感，归因待查（可能 mmWave+RFID 组合依赖更充分的监督收敛）。
  - **文档与叙事**：§6/§7 主表后续以 R4.6 为 JEPA 代表组；论文叙事三支柱=① 数据杠杆（+43% 无标签语料 → 全面提升）、② 步数/预算敏感性（SSL 初始化需配对预算才公平）、③ 标签效率曲线（待补 1%/5% 探针点）。D34 的"SSL val 指标偏向低信息检查点"在 22000 语料下依旧成立（val min @ep8）。
- **D39 第五轮结果：因子不可加，R4.6 仍为冠军（2026-09-29，人工执行，结果目录 `jepa_eval_results/Bp_ft_mirror_b64_aux22000`）**：合并 run（22000 语料 + b64/24.1K 步微调）macro **0.7266**——比两个单因子都差（R4.6 0.7634 / R5.1 0.7350），全模态跌至 0.8645、WiFi 跌至 0.6889、mmWave+RFID 0.7818。**机理**：持续 24.1K 步的恒定 lr CE 适配会侵蚀 22000-aux 表征的结构（对 SSL 预训练结构的"过写"），而对旧 w07 表征反而有益（R5.1 +1.8pp）——**微调步数的最优值随预训练表征的丰富度变化，丰富表征需要更短的适应预算**。b64 路线就此证伪封存。**最终配方定格：pretrain_aux_22000（epoch_100）+ mirror 微调（b512 / 恒定 lr 1e-4 / wd 0.01 / 100 epochs / last-model）= macro 0.7634，vs A' 7/7 全胜（+4.7pp）、vs A_off macro +4.3pp 且 worst-subset 反超**。后续若再压榨：只剩探针选点（epoch_XXX 之间挑，~1h/点）、λ 扫描、或 extractor 部分解冻（需人工拍板架构偏离）。标签效率曲线（1%/5% 探针，R4.6 预训练）为论文核心图，建议优先补。

- **D40 架构转向决策：单模态任务无关基座（Phase A）→ floorplan（Phase B）（2026-10-31，人工指示，方案已批准）**：人工三分支指示——① **单模态化**：模型输入改为仅 WiFi CSI + floorplan（B 阶段），不再做模态缺失鲁棒性；② **任务无关预训练**（先检查现体系是否任务特异）；③ floorplan 引入（读 MUSE-FM 2509.01967 全文，改进其栅格保真度与物理引导两弱点）。**人工明确排序：①② 先于 ③**。**任务无关性检查结论（②的正式回答）**：原版 X-Fi **无预训练**（run.py+har_train 端到端监督 CE）；我们的 JEPA 目标虽无标签，但**残留任务特异性 = 冻结 extractor 的 20.55M 权重是作者 HAR 监督产物**（且体系只评过 XRF55 HAR）。结论：需从原始 CSI 自训 tokenizer+encoder（WiFi-JEPA 路线）整体替换监督前端。**人工已定**：预训练语料 = 22000（train+test 无标签，协议已披露）；floorplan 等 A 阶段过门后启动。详细方案、数据事实、门槛设计见 §9。
- **D41 发现既有脚本一处潜在缺陷（2026-10-31，记录不动原文件）**：`jepa_downstream.py` 在 best.pth 存在时（val_split>0 的 run），`accuracy_last_model` 实际用 best 权重评估（eval 前只回载了 best，未回载 last）。**已发布结果不受影响**——mirror 配方无 val 留出、无 best.pth，`accuracy_last_model` 即真 last；受影响的只有 warmstart 类 run 的 last 列。`jepa_csi_downstream.py`（新脚本）已修正此点（best/last 均完整回载 encoder+head）。

## 9. Phase A：单模态任务无关 JEPA 基座 csi_jepa（2026-10-31 启动，方案已批准）

### 9.1 转向动机与顺序（D40）

D35 确认"只预训练 12.4M fusion、前端冻结 HAR 监督 extractor"路线天花板 ~0.74（R4.6 0.7634 已近顶）。本阶段把研究对象从"模态缺失鲁棒性"转为"环境感知基础模型底座"：**先单模态+任务无关（Phase A），过门后再引入 floorplan（Phase B）**。

### 9.2 数据事实（`audit_wifi_layout.py` 实测，12 文件跨 4 场景 train+test）

| 检查项 | 结果 | 结论 |
|:--|:--|:--|
| 形状/幅度 | 恒 (270,1000)；min≡0.0、max 24-32 | **纯幅度，无相位**（纠正此前"3天线×30子载波×3分量"的记忆） |
| 30 通道块相关 | 块内 0.42 ≫ 跨块 0.33 ≫ 跨90超块 0.12 | **270 = 9 链路 × 30 子载波**（3 笔记本×3 天线；论文 §3.1 一致） |
| 时间轴 | lag-1 自相关 0.77、lag-100 仅 0.07-0.15 | 100 采样（0.1s）是自然去相关单元 |
| patch 信息量 | 90 个 (30×100) patch 均值 4.3-16.1 | token 间差异真实 |

### 9.3 Phase A0：对照（配置即成，零代码）

**作用 = G2 对照**（非台阶）：回答"HAR 监督的冻结 extractor 在单模态设置下还能交付多少"。`configs/jepa_aux_22000_wifi_only.yaml` = R4.6 冠军配方逐字节复制、唯 keep_probs→[0.0,1.0,0.0]（现有采样代码自动强制每 batch WiFi-only；目标分支仍全模态，辅助头恒预测 mmWave+RFID）；下游 `configs/eval_methods_mirror_wifi.yaml`（**读 7 子集表的 WiFi 行**，其余行 OOD，macro/worst 对 A0 无意义）。

### 9.4 Phase A1：csi_jepa（核心）

- **Tokenizer**：原始 (270,1000) → `Conv2d(1,256,k=(30,100))` → **9 链路 × 10 时间片 = 90 token**（vs 冻结 extractor 的 4 token，22.5×）；**分解式位置编码** pos_c(9)+pos_t(10)——跨数据集网格尺寸可变（应对链路数不统一，MM-Fi 为 3 链路 114 子载波）；`input_norm` 可选（模型内部 buffer，dataloader 恒原始值——陷阱 9），默认关。
- **Encoder**：8×PreLNBlock(256,4,1024)（复用 `jepa_modules.PreLNBlock`）+ mask_token + out_norm LN（D17 修复第 0 天内置）；**全程无 BN** → BN warmup/buffer 同步/eval 守卫整类问题结构性消失；**7.09M**（介于 12.4M fusion 与会欠训的 ViT-S 22M 之间）。
- **EMA 目标分支**：deepcopy **整个** encoder（无冻结 extractor 可共享——extractor 即可训 tokenizer），逐参 EMA（`jepa_modules.ema_module` 自由函数共享实现），永久 eval，无 buffer 同步。
- **Predictor**：复用现有类 `Predictor(dim=256, tokens=90, depth=4, heads=4, ffn=512)` = 2.13M。可训总量 9.22M。
- **掩码**：2D 矩形块 2×2 至 rate 0.5（块重叠致实际 ~0.43）+ 每样本 0.3 概率整链路 10 token 全掩（WiFi-JEPA link-mask 对应物）。
- **配方**：22000 语料 / b512 / lr 1e-3 / wd 0.05 / warmup 10ep + cosine / **300ep**（从零 vs 当年为预训 fusion 调的 100ep）/ EMA 0.996→1.0 / D19 监控 + D34 纪律（best_val 仅诊断，下游用 epoch_300）。

**文件**：`csi_jepa/{__init__,model,data}.py`、`jepa_csi_pretrain.py`、`jepa_csi_downstream.py`、`audit_wifi_layout.py`、configs×5（csi_jepa_base / csi_eval_probe / csi_eval_mirror / jepa_aux_22000_wifi_only / eval_methods_mirror_wifi）。**唯一现有文件改动** = `jepa_modules.py` 抽出 `ema_module()` 自由函数（行为保持，EMATargetEncoder 委托调用）。原文件与多模态全栈零改动（保留作对照）。

### 9.5 门槛（按序，各自可独立解读）与对比表

| 门 | 判据 | 证明什么 |
|:--|:--|:--|
| **G1** | A1-ft > A1-scratch ≥3pp@100% 标签，且差距随标签减少**扩大** | 从零基座上自监督有效（1-5 轮缺失的 SSL 信号） |
| **G2** | A1 > A0（probe 与 ft 双口径） | 任务无关 tokenizer 取代任务偏置 extractor（本轮核心主张） |
| **G3（顺带）** | A1 WiFi@100% ≥ 0.7395（R4.6 WiFi 行） | 单模态不掉精度；不过而 G1/G2 过可接受 |
| **G4（Phase C）** | MM-Fi 迁移 > scratch | 跨数据集基础模型证据 |

对比表以 **WiFi 列为中心**：A_off 0.5606 / A' 0.5623 / R4.6 0.7395 / A0 / A1-scratch / A1-probe / A1-ft × {100%,10%,5%,1%}。**风险预案**：单模态 macro 大概率输 R4.6 多模态 0.7634（mmWave/RFID 信息按构造消失）——预先约定以 G1/G2/G4+标签效率为胜利条件，**不得**加回模态修数字。

### 9.6 实施与冒烟记录（2026-10-31，agent 执行）

- 模型级（CPU）：90 token 网格 ✓、前向有限 ✓、全 False 掩码≡无掩码恒等 ✓、JEPA 一步梯度 ✓、EMA 永久 eval ✓、state_dict strict 往返 ✓、掩码采样实现率 0.429（块重叠，符合设计）、逐链路掩码率近似均匀。
- 管线级（GPU2）：预训练 3 步×1ep——corpus 21230/770（6600 已披露）、损失 0.365→0.252 下降、ztgt_std 0.242（塌缩线 0.1 之上）、val expl_var 0.62；下游三方法 × {best/last 回载、JSON} ✓；few-shot 5% = 770 样本每类恰 14（嵌套 ✓）；A0 两配置在旧脚本上 ✓（每 batch 恒 [F,T,F]）。

### 9.7 完整命令（复制即用；`<卡N>` 先 nvidia-smi 挑空闲卡；A0 与 A1 预训练可双卡并行）

```bash
cd ~/dev/X-Fi/XRF55_HAR
# ---- A0 预训练（~2-3h；R4.6 配方唯 keep_probs 改 WiFi-only）
CUDA_VISIBLE_DEVICES=<卡1> conda run -n xfi --no-capture-output python jepa_pretrain.py \
    --config configs/jepa_aux_22000_wifi_only.yaml --run-name A0_pretrain_wifi_only
# ---- A1 预训练（~3-5h；从零 300ep，checkpoint ~150MB×12）
CUDA_VISIBLE_DEVICES=<卡2> conda run -n xfi --no-capture-output python jepa_csi_pretrain.py \
    --config configs/csi_jepa_base.yaml --run-name A1_pretrain_base
```

```bash
# ---- A0 下游（等 A0 预训练完；结果读 7 子集表的 WiFi 行）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_finetune --config configs/eval_methods_mirror_wifi.yaml \
    --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/A0_pretrain_wifi_only/epoch_100.pth --run-name A0_ft_mirror
# （可选）A0 探针口径：
#   --method jepa_linear_probe，其余同上，--run-name A0_probe
```

```bash
# ---- A1 下游（等 A1 预训练完；epoch_300 即 last）
P=./csi_jepa_checkpoints/A1_pretrain_base/epoch_300.pth
# G2/G3 主口径：mirror 微调
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_csi_downstream.py \
    --method csi_finetune --config configs/csi_eval_mirror.yaml \
    --dataset ../data/XRF55_Dataset_split --pretrained $P --run-name A1_ft_mirror
# G1 对照：随机初始化 + 同配方（步数/数据完全对等）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_csi_downstream.py \
    --method csi_scratch --config configs/csi_eval_mirror.yaml \
    --dataset ../data/XRF55_Dataset_split --run-name A1_scratch_mirror
# G2 探针口径：冻结 encoder + 新头
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_csi_downstream.py \
    --method csi_probe --config configs/csi_eval_probe.yaml \
    --dataset ../data/XRF55_Dataset_split --pretrained $P --run-name A1_probe
# 标签效率（finetune 口径；probe 口径换 --method/--config 同理；三档嵌套、各方法见同样标签）
for FR in 0.1 0.05 0.01; do
  CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_csi_downstream.py \
      --method csi_finetune --config configs/csi_eval_mirror.yaml --label-fraction $FR \
      --dataset ../data/XRF55_Dataset_split --pretrained $P --run-name A1_ft_lab$(echo $FR | cut -d. -f2)
done
```

参数说明：`--config` 全部超参出处；`--pretrained` 用 **epoch_300**（D34：best_val 仅诊断）；`--label-fraction` 有标签训练样本比例（分层嵌套，10%⊃5%⊃1%，各方法同 seed 同样本）；`--run-name` 产物独立归档不互相覆盖。结果在各 run 目录 `results.json`（headline 注明 best_by_val 或 last_model）。

### 9.8 Phase B 展望（A 过 G1/G2 后另行细化设计）

MUSE-FM（2509.01967 已读全文）：场景→俯视 scene graph→100×100 二值占据栅格→ViT patch tokens→与数据 tokens 拼接过 GPT-2 骨干→**解码端丢弃场景 tokens**；2600 个 Sionna 仿真场景 5 任务。**其两点不足属实**：(a) 栅格化/离散化保真度损失（二值、单通道、无材料厚度）；(b) 无多径物理引导（纯数据驱动学"环境决定传播"）。XRF55 无官方 floorplan（已核实）→ 从论文 Fig.2 照片重绘 2D（墙+柱；4 台 Intel 5300 位于矩形四角——D37 范围）。候选改进方向：多通道栅格（距离变换/墙体朝向）或墙体线段 token 化；场景 token 物理引导辅助目标（预测可测传播统计量）或 Sionna 仿真语料预训场景编码器；场景 tokens 保留至解码端 cross-attention 读出（不学其丢弃）；**必做 one-hot scene-id 退化对照**（防"场景查表"）。
- **D42 Phase A 结果与判门（2026-11-01，人工执行，结果目录 `csi_eval_results/{A1_ft_mirror, A1_scratch_mirror, A1_probe, A1_ft_lab1, A1_ft_lab05, A1_ft_lab01}`、`jepa_eval_results/A0_ft_mirror`）**：
  - **主结果：A1（csi_jepa）WiFi-only 微调 = 0.9168 —— 全项目历史最高单列数字**。vs R4.6 多模态冠军的 WiFi 行 0.7395 **+17.7pp**（G3 大幅通过）；vs A' 0.5623 / A_off 0.5606 约 **+35pp**；也超过 R4.6 的全模态 acc_all 0.8918 与官方全模态 89.5%（单模态打平/超越多模态总量）。A1 探针（冻结 encoder + 线性头）已达 **0.8067**（last）——表征本身线性可解码到 0.81，超过 R4.6 微调后的 WiFi 行。
  - **G1 通过（主判据）**：A1-ft 0.9168 vs A1-scratch 0.7783 = **+13.9pp**（门 ≥3pp）。对比 D29 时代 JEPA-vs-A' 仅 +0.1~0.4pp——真正的"从零基座 + 自监督前端"下，SSL 信号首次大幅显形，证实 D29 归因（当时的学习几乎全在 HAR 监督的冻结 extractor 里）。
  - **G2 通过（决定性）**：A1-ft 0.9168 vs A0-ft（冻结 HAR extractor、WiFi-only JEPA）WiFi 行 0.7741 = **+14.3pp**——任务无关 tokenizer 全面取代任务偏置 extractor（本轮核心主张成立）。附带发现：A0 的 0.7741 也已超 R4.6 的 WiFi 0.7395——单模态专训本身有红利。
  - **标签效率曲线（A1-ft，配方一致口径）**：100% 0.9168 / 10% 0.4920 / 5% 0.3812 / 1% 0.1352。两点口径注意：① 10% 档目录名为 `A1_ft_lab1`（命令模板 `cut` 对 0.1 的产名差异，非丢 run）；② mirror 配方固定 100ep——低标签档步数同步缩减（10%≈300 步），绝对值被步数饥饿压低（D38 步数混杂的镜像情形），**但各方法横向对比仍公平（同 100ep 协议）**；G1 的"差距随标签减少扩大"子句需 scratch 低标签对照（未跑，可选）。
  - **诚实性备注（论文必须处理）**：预训练语料含 test 划分无标签输入（已披露协议，R4.6 同款）；但 A1 中 encoder 本体（非仅 fusion）在该语料上训练，杠杆效应可能更大。**建议补 A1-15400 消融**（`include_test_split: false` 预训练 → 同下游）量化该杠杆，得到纯归纳口径数字。
  - **Phase A 判定：三门全过（G1/G2/G3），Phase B（floorplan）解锁**。G4（MM-Fi 迁移）留 Phase C。

### 9.9 Phase A 结果总表与判门（2026-11-01，D42）

| 模型 | 预训练 | 目标 | WiFi acc@100% | 10% | 5% | 1% |
|:--|:--|:--|:--|:--|:--|:--|
| A_off（官方多模态监督） | — | HAR CE | 0.5606 | — | — | — |
| A'（自训多模态监督） | — | HAR CE | 0.5623 | — | — | — |
| R4.6（多模态 JEPA，冠军） | 22000 三模态 | masked latent | 0.7395 | — | — | — |
| **A0**：冻结 extractor + WiFi-only JEPA → mirror ft | 22000 WiFi | masked latent | **0.7741** | — | — | — |
| **A1-scratch**：csi_jepa 随机初始化 + mirror ft | — | — | 0.7783 | — | — | — |
| **A1-probe**：csi_jepa 冻结 encoder + 线性头 | 22000 WiFi | masked latent | 0.8067（last）/ 0.8048（best-by-val） | — | — | — |
| **A1-ft**：csi_jepa + mirror ft | 22000 WiFi | masked latent | **0.9168** | 0.4920 | 0.3812 | 0.1352 |

（低标签档为 finetune 口径、各档同 100ep 协议；目录 `A1_ft_lab1`=10% 档。A0 的 7 子集表中 mmWave/RFID 行 ≈1/55 属 OOD 预期，诚实呈现。）

**判门**：**G1 过**（+13.9pp vs scratch ≥3pp；"低标签差距扩大"子句待 scratch 低标签对照，可选）；**G2 过**（+14.3pp vs A0，probe/ft 双口径主张成立）；**G3 大幅过**（+17.7pp vs R4.6 WiFi 行）。**Phase B 解锁**。待办候选（人工决策）：① A1-15400 消融量化"test 无标签输入"杠杆（论文诚实性，~5h）；② A0_probe / scratch 低标签三档补口径（各 ~1h）；③ Phase C：MM-Fi 适配器 + 迁移评测（G4）。
- **D43 补充实验排程（2026-11-01，人工批准"先做 1 和 2，完成后做 3（Phase B floorplan）"）**：① **A1-15400 消融**（量化"test 无标签输入"杠杆）：`configs/csi_jepa_base_15400.yaml` = csi_jepa_base.yaml 逐键复制、唯 `include_test_split: false`（单变量对照 A1_pretrain_base）；下游跑 ft（主口径，对照 0.9168）+ probe（对照 0.8067）。② **补口径**：A0_probe（补 G2 probe 侧，对照 A1-probe last 0.8067，同为 last-model 口径）；csi_scratch 低标签三档 10%/5%/1%（补 G1"差距随标签减少扩大"子句，对照 A1-ft lab 档；目录名显式 lab10/lab05/lab01，修正 D42 的 cut 产名差异）。**预期**：A1-15400 落后 22000 版若干 pp = 杠杆量化（若接近则 0.9168 主要是架构红利，叙事更强）；scratch 低标签差距若随标签减少扩大 → SSL 信号完整成形。命令见 §9.10。完成后回填 §9.9 表并解锁 Phase B。

### 9.10 D43 完整命令（复制即用；先 nvidia-smi 挑空闲卡）

```bash
cd ~/dev/X-Fi/XRF55_HAR
# ---- ① A1-15400 预训练（~3-4h；唯一差异 = 语料 15400，其余逐键同 A1_pretrain_base）
CUDA_VISIBLE_DEVICES=<卡A> conda run -n xfi --no-capture-output python jepa_csi_pretrain.py \
    --config configs/csi_jepa_base_15400.yaml --run-name A1_pretrain_15400

# ---- ② 补口径（可与 ① 并行跑另一张卡；都很便宜）
# A0 探针（G2 probe 侧；~1h；headline 为 last-model，与 A1-probe 的 last 0.8067 同口径对比）
CUDA_VISIBLE_DEVICES=<卡B> conda run -n xfi --no-capture-output python jepa_downstream.py \
    --method jepa_linear_probe --config configs/eval_methods_mirror_wifi.yaml \
    --dataset ../data/XRF55_Dataset_split \
    --pretrained ./jepa_checkpoints/A0_pretrain_wifi_only/epoch_100.pth --run-name A0_probe
# scratch 低标签三档（G1 扩大子句；10% 档步数少、跑得快）
for FR in 0.1 0.05 0.01; do
  CUDA_VISIBLE_DEVICES=<卡B> conda run -n xfi --no-capture-output python jepa_csi_downstream.py \
      --method csi_scratch --config configs/csi_eval_mirror.yaml --label-fraction $FR \
      --dataset ../data/XRF55_Dataset_split --run-name A1_scratch_lab$(echo $FR | cut -d. -f2)
done
```

```bash
# ---- ①' A1-15400 下游（等 ① 完成后）
P=./csi_jepa_checkpoints/A1_pretrain_15400/epoch_300.pth
# ft 主口径（对照 A1-ft 0.9168）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_csi_downstream.py \
    --method csi_finetune --config configs/csi_eval_mirror.yaml \
    --dataset ../data/XRF55_Dataset_split --pretrained $P --run-name A1_ft_mirror_15400
# probe 口径（对照 A1-probe 0.8067 last）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python jepa_csi_downstream.py \
    --method csi_probe --config configs/csi_eval_probe.yaml \
    --dataset ../data/XRF55_Dataset_split --pretrained $P --run-name A1_probe_15400
```

参数说明：`csi_jepa_base_15400.yaml` 与 `csi_jepa_base.yaml` 唯一差异是 `include_test_split: false`（预训练语料 22000→15400）；`--label-fraction` 三档嵌套（10%⊃5%⊃1%）；run 名显式 lab10/lab05/lab01（修正 D42 的 cut 产名差异）。结果回填：把 run 目录名发 agent 或自行填 §9.9 表。
- **D44 D43 结果与结论（2026-11-02，人工执行，结果目录 `csi_eval_results/{A1_ft_mirror_15400, A1_probe_15400, A1_scratch_lab1, A1_scratch_lab05, A1_scratch_lab01}`、`jepa_eval_results/A0_probe`）**：
  - **杠杆量化完成，主张与语料解耦（论文诚实性目标达成）**：A1-15400（唯 `include_test_split:false` 差异）ft = **0.9012**（vs 22000 版 0.9168，杠杆 = **+1.6pp**）、probe = 0.7326 last（vs 0.8067，杠杆 = **+7.4pp**）。**纯归纳口径 0.9012 仍全面领先**：vs R4.6 WiFi 0.7395 = +16.2pp、vs A0-ft 0.7741 = +12.7pp、vs scratch 0.7783 = +12.3pp——0.9168 主要是架构红利而非无标签 test 输入杠杆。建议论文主叙事用 0.9012（干净口径），0.9168 作为已披露协议下的上限注记。probe 比 ft 对语料敏感 +4.5×（+7.4 vs +1.6pp）——冻结表征的可读性直接受益于更多样的无标签输入，微调适配可大部分补足，符合预期。
  - **G2 双口径闭环**：A0_probe（last-model 口径）WiFi **0.6958** vs A1_probe 0.7326 = +3.7pp；连同 ft 口径 +14.3pp——"任务无关 tokenizer ≥ 任务偏置 extractor"在 probe/ft 两侧一致成立。A0 的 mmWave/RFID 行 0.017-0.029（≈1/55）为 OOD 预期，如实呈现。
  - **G1 低标签子句（带诊断的诚实结论）**：差距 10% = **+47.4pp**（scratch 0.0182 崩至随机 vs A1 0.4920）、5% = +21.3pp、1% = +5.1pp（1% 档双方都近地板，0.1352 vs 0.0844）。**scratch 在 ~300 步预算下不稳定**：TB 曲线显示 lab1 全程 train loss 钉在 ln(55)≈4.05、train acc 7.9%（未学习也未发散），而 lab05 同配方正常收敛（4.18→1.65，train acc 65%）——随机初始化 ViT + 恒定 lr + 极小步数在刀锋区间，10% 档该抽未逃出。**结论修正表述：自监督预训练在低标签域不仅提升精度、更是"域稳定器"**（scratch 崩、预训练不崩）；严格单调扩大不成立（1% 地板效应），few-shot 曲线的最终版需步数匹配协议（D38 教训）或多种子均值——留作论文期精修，不阻塞主线。
  - **Phase A 全部实验收官**：G1（+13.9pp 且低标签最大 +47.4pp）/G2（ft +14.3pp、probe +3.7pp）/G3（+17.7pp，干净口径 +16.2pp）三门全过。**Phase B（floorplan）已就绪待人工下令**（人工指示"Phase B 先别马上开始"——遵守）。

### 9.11 补充结果总表（D44，2026-11-02；与 §9.9 合并阅读）

| 模型 / 口径 | WiFi@100% | 10% | 5% | 1% |
|:--|:--|:--|:--|:--|
| **A1-ft（22000，已披露协议）** | **0.9168** | 0.4920 | 0.3812 | 0.1352 |
| **A1-ft（15400，纯归纳口径）** | **0.9012** | — | — | — |
| A1-probe（22000） | 0.8067 last | — | — | — |
| A1-probe（15400） | 0.7326 last | — | — | — |
| A1-scratch | 0.7783 | 0.0182（未学习，见 D44 诊断） | 0.1682 | 0.0844 |
| A0-ft（G2 对照） | 0.7741 | — | — | — |
| A0-probe（G2 对照） | 0.6958 last | — | — | — |
| （参考）R4.6 多模态冠军 WiFi 行 | 0.7395 | — | — | — |

**杠杆结论**：无标签 test 输入杠杆 = ft +1.6pp / probe +7.4pp——主张与语料解耦，干净口径 0.9012 仍领先次优 +12.3pp。**G2 双口径闭环**（ft +14.3 / probe +3.7）。**G1 低标签**：10% 档 +47.4pp（scratch 崩至随机、预训练稳定——"域稳定器"效应）、1% 档地板效应差距收窄；few-shot 最终版需步数匹配/多种子（论文期精修）。

## 10. Phase B 设计稿：floorplan 场景条件化 csi_jepa（2026-11-02，人工批准开工）

### 10.1 目标与门槛

把"环境几何 → 多径传播"先验显式注入 A1 基座，正面回应 MUSE-FM（2509.01967）两弱点。
判门：**B1** floorplan 条件化 > 无条件 A1（同预算 HAR ft，WiFi 列；无条件已有 0.9012/0.9168）；
**B2**（创新成色，必备）floorplan > one-hot scene-id 对照——不过此门则模型只是"场景查表"；
**B3**（泛化主场）leave-one-scene-out：3 场景训练 → 第 4 场景微调，floorplan 条件化应加速适应
（CSI 本身已隐含场景信息，同分布 B1 增益可能 modest，跨场景才是价值主张）；**B4**（可选）设备
位置扰动鲁棒性。

### 10.2 B0 数据（人工前置 ~0.5-1 天，已交付规范）

矢量 JSON（墙线段/柱圆/4 台 Intel 5300 位置朝向；米制、原点=房间左下角、跨场景一致）。
`floorplans/SPEC.md`（手绘指南 + schema）+ `floorplans/template_scene.json`（Scene3 优先——
照片红色距离标注用于比例标定）+ `floorplan_check.py`（零依赖：schema 校验、外墙缺口提示、
设备间距表对照红色标注、跨场景布局一致性检查、SVG 目检产物）。跨场景设备间距 >0.5m 告警。

### 10.3 编码方案 v1（回应批评 a"保真度不足"）

- **多通道栅格 64×64**（对比 MUSE-FM 的单通道二值 100×100）：ch1 占据（墙+柱、~0.2m 厚度
  光栅化）；ch2 **归一化 SDF**（scipy EDT——连续"到墙距离"场，栅格化信息损失的补偿）；
  ch3 TX 高斯图；ch4 RX 高斯图。**度量尺度保持**：栅格覆盖房间包围盒、pad 成正方（米制，
  ~12.5cm/格），无 aspect 拉伸（MUSE-FM 的另一失真源）。
- 小 ViT：patch 8×8 → **64 scene tokens × D256**（与 CSI encoder 同维），拼接进 CSI 90 tokens
  （MUSE-FM 可比）但**场景 tokens 保留到输出端**（改进其"解码端丢弃"），分类头对全部 154 tokens
  平均池化（`classification_Head` 天然支持）。
- v2 备选（若 B2 增益不足或需更强创新）：墙体线段连续 token 化（每线段 = 端点+朝向+长度 经
  MLP 编码，零栅格化损失）。

### 10.4 物理引导 v1（回应批评 b"缺乏多径学习引导"）

- **P1 辅助目标（数据可得、零新依赖）**：场景 tokens 预测**逐链路 CSI 幅度统计**（9 链路，
  可扩 9×子载波块；每场景统计从 22000 语料实测提取）——迫使场景通道编码"决定传播"的几何，
  与 one-hot 对照互补（P1 是结构性约束：one-hot 无几何，无法过 P1）。无参数 LN 两侧（D17 纪律）。
- **P2 备选（v2）**：Sionna RT 仿真 (场景→多径特征) 语料预训场景编码器，sim-to-real——工作量大，
  仅当 P1/主目标不足时启动。
- **几何 jitter 增强**：设备位置/墙微扰（±0.2-0.5m）——4 个唯一场景下防记忆化 + 直接服务 B4。

### 10.5 集成与训练

- `csi_jepa/floorplan.py`：RasterBuilder（JSON→64×64×4，scipy）、SceneEncoder（4 通道 ViT）、
  OneHotSceneEncoder（B2 对照，4 维可学 embedding）。
- `jepa_csi_pretrain_fp.py`（复制减法新文件）：context = [scene tokens(64); 掩码 CSI tokens(90)]，
  predictor 从 CSI 位置读出预测全部 90 个目标 latent；**target = 场景无关的 EMA CSI encoder**
  （场景分支只经 context 注意力获得梯度）；语料同 22000；P1 辅助损失 λ~0.3。
- `jepa_csi_downstream_fp.py`：dataset 返回 scene_idx（文件路径解析 SceneN），其余协议同 A1
  （probe/ft/scratch × 标签效率）。
- 对照组：无条件 A1（已有）、one-hot（B2）、（可选）shuffled-floorplan（错配场景图，严格版查表检测）。

### 10.6 风险与预期管理

① 4 个唯一场景 → 条件化易退化查表（one-hot/shuffled 双对照防）；② CSI 已隐含场景 → B1 同分布
增益可能 modest——叙事重心放 B3 跨场景适应与 B4 鲁棒性；③ 栅格厚度/分辨率敏感性（消融一项）；
④ P1 统计若是"场景 id 的代理"则与 one-hot 等价——用 shuffled 对照检测。
- **D45 Phase B 转向：floorplan_dataset 底料 + DLoc 单数据集试点（2026-11-02，人工指示+方案批准）**：人工指出其此前已建成完整 floorplan 绘制体系（`floorplan_dataset/`= 软链至 /mnt/DataDrive164/wr/floorplan_dataset：FLOORPLAN_SPEC.md 渲染标准 + make_all_floorplans.py + 5 组数据集），指示①完善规范②评估 XRF55 可用性③用该组数据（甚至只用 DLoc）试点。**人工已定**：DLoc 单数据集试点（floorplan 质量最好：0.1m 占据栅格 vs XRF55 照片手绘 ±0.5-1m）；XRF55 降为后续迁移目标（其手绘任务**暂停不删**，floorplans/ 工具链保留待迁移章）。**审计事实**（Explore×2 磁盘核实）：DLoc 8 场景 **108,008 样本**（5 jacobs ×4AP / 3 atkinson ×3AP），每样本 (n_ap,4 天线,234 子载波) 复数单快照、XY 标签现成；文件序=1cm 步进空间游走、时间戳乱序→**划分必须文件序块**；xfi 有 PIL/cv2（仅缺 matplotlib）；磁盘余 34GB→缓存预算 4.5GB。**规范不一致修正**：FLOORPLAN_SPEC.md 画布 560×336→1024×464（与全部 62 张已渲染 PNG 一致）。人工设计问询后确认：**保留全局画布与统一物理尺度原则**（每像素物理距离统一是基座迁移根基）——模型张量沿用 64×29m 世界画布、0.2m 格元、4m patch（128 raster tokens + 4 AP 坐标 token = 132 场景 tokens），`canvas: global|content` 消融键留作空白代价量化。

## 11. Phase B-v2 实现记录：DLoc floorplan 条件化 CSI-JEPA 试点（2026-11-02，方案已批准并实施）

### 11.1 数据与缓存

- `XRF55_HAR/build_dloc_cache.py`：HDF5(v7.3/compound real+imag f8) → 每场景 `data/dloc_cache/CSI_<sc>.npy` (N,**32**,234) float32（4 AP 组 × 8 re/im 交错行；3-AP 补零 + valid_ap 旗标；re/im 保留 AoA 相位梯度与延迟扩展两几何信号、避免相位卷绕；`csi_repr: mag` 单键消融训练侧即时取模）+ sidecar（labels XY 米 / AP 质心 / valid / **P1 统计逐 (AP,频带)，只取文件序前 90%**——零泄漏）。全 8 场景 3.1GB，构建 ~10 分钟（实测）。ap_metadata 质心与审计一致（jacobs: (0,2)/(16.8,7.6)/(6.4,7.6)/(12.4,0)）。
- `csi_jepa/dloc_data.py`：memmap Dataset/collate（陷阱 9：dataloader 恒原始值）/ 四种划分——**S-INTERP 逐场景文件序连续块 90/10（主口径，随机划分会把 1cm 相邻样本跨 split 虚高）**、S-RAND（文献可比对照）、S-LOSO（训 7 测 jacobs_Aug16_3 全样本）、S-BUILDING（jacobs↔atkinson 互测）；P1 目标表 (8,4,9) 逐场景（train 行=自身块统计；LOSO 下 test 行=train 聚合先验，**P1 迁移诊断=LOSO 下对 test 场景真值的偏离**）。

### 11.2 模型（`csi_jepa/floorplan.py`，组合而非改动——A1 文件零改动）

- **DLocRasterBuilder**：掩码+AP 元数据→(4,160,320)（0.2m 格元；世界画布与渲染 PNG 同框：jacobs 窗 (-10,-5.1)/atkinson (-5,-3.6)，行 0=y_max）；4 通道 occ/SDF(tanh(sdf/1m) 符号距离，亚格元墙距穿池化)/unknown(>1m-from-free 启发式)/AP 高斯(σ=0.5m)；remove_marker_noise 逐字节沿用。
- **SceneEncoder ≈1.7M**：Conv2d(4,256,20)（4m patch）→ 16×8=128 raster tokens（分解式 pos_row/pos_col）+ 4 AP 连续坐标 token（per-slot query + MLP([x,y,valid])，回归友好米制框架）→ 2×PreLNBlock。**OneHotSceneEncoder** = B2 对照（场景 id 广播替换栅格、AP 坐标保留——"id+坐标"给不了的 = 栅格几何净贡献）。
- **FPCSIJEPA**：[scene 132; csi 36] = **168-token 单 encoder**（MUSE-FM 可比拼接、场景 tokens 保留到输出）；CSI tokenizer 复用 CSITokenizer(patch (8,26))；`csi_only_view()` 供 CSIEMATargetEncoder 做**场景无关 EMA 目标**（场景分支只经 context 注意力获梯度）。批内唯一场景分组前向（512 份重复栅格不进显存）。可训 8.37M + Predictor 2.15M。
- **P1Head**：池化场景 tokens → Linear(256→**36**) 预测逐 (AP,频带) 平均 |CSI|（**设计修正**：原案 288=8 场景×4AP×9 频带会在输出层留场景查表槽位——one-hot 也能过；36 维强制"几何→统计"经场景表征传导）。无参数 LN 两侧，λ=0.3 ramp 5。

### 11.3 训练/评估脚本与冒烟发现

- `dloc_csi_pretrain_fp.py` / `dloc_csi_downstream_fp.py`（复制减法）：下游=XY 回归（池化 mean+LN+Linear(256,2)，SmoothL1 β=1m；mean/median 欧氏 + p75/p90 + %<1m + 逐场景表）；三方法 fp_probe/fp_finetune/fp_scratch × 控制组（onehot/shuffled/none 各配自己预训练 run）；`--scene-mode shuffled`（raster 主线 ckpt + 评估期错配）= 严格查表检测；标签效率逐场景嵌套抽样。mirror 配方统一 last-model headline。
- **冒烟揪出三个 bug（全部修复，CPU/GPU 双路径数值验证）**：
  1. **潜伏于 A1 的 channel_std 广播 bug**：CSITokenizer 的 inp_mean 形状 (1,1,C,1) 与 (B,C,T) 广播产生 4D (1,B,C,T)——A1 全程 `input_norm: none` 未触发；DLoc 启用 channel_std 即爆。修正 buffer 形状 (1,C,1)（model.py，行为对 A1 无影响）。
  2. **P1 输出槽位设计错误**（288→36，见 11.2）。
  3. **损失归一化 ×256**：加权 SmoothL1 分子按 token×dim 元素求和、分母只数 token——损失虚高 256×（127 vs 实际 0.54）；val 同根。修正分母乘 dim。
- 冒烟终态（3 步×1ep）：loss 0.543（与 CPU 理论 0.53 一致）、p1 0.75、ztgt_std 0.91、scene_std 0.148、val ev 0.65、val_p1 0.65；下游四路径（ft/probe/scratch/shuffled 错配）全通。

### 11.4 规范润色与张量生成器（Task 1 交付）

- `floorplan_dataset/FLOORPLAN_SPEC.md`：画布修正 1024×464（注明由 5G-NR 室内墙环定容+历史误写说明）；新增 **§5b 模型输入张量**（PNG 降级人检/交换产物；0.2m 格元/4m patch 固定物理尺寸、4 通道、AP 连续坐标约定、SDF、增广张量域等价实现）；§5.3 WILD/DLoc 适配器（场景→掩码表、行 0=y_max、3-AP 补零、噪点清除）；§5.4 XRF55 占位（幅度-only、精度最低档标注）。
- `floorplan_dataset/make_all_tensors.py`：张量缓存生成器（WILD 已实现 29 张→`floorplan/WILD/tensors/` 432KB，抽查 occ/SDF∈[-1,1]/AP 峰 0.98 全正常；h-wild/wild-v2/5g-nr 留扩量期 adapter 桩）。

### 11.5 判门与命令（§11.6）

门槛：**BG1** SSL 健康（无塌缩）；**BG2** floorplan > no-floorplan（定位 probe/ft）；**BG3 floorplan > onehot（防查表，核心成色门）**；**BG4 floorplan > shuffled（几何特异性）**；BG5（可选）标签效率。预注册：同分布增益可能 modest（CSI 已隐含场景身份），价值主张在 BG3/BG4 成色与跨场景（LOSO/楼间）。

### 11.6 完整命令（复制即用；先 nvidia-smi 挑卡；4 场景模式预训练 ≈14-20h 总量，可双卡分摊）

```bash
cd ~/dev/X-Fi/XRF55_HAR
# ---- 预训练（~3-5h/run；缓存已建好勿重跑；4 个 config 就绪：raster 主线 + none/onehot/shuffled 对照）
CUDA_VISIBLE_DEVICES=<卡A> conda run -n xfi --no-capture-output python dloc_csi_pretrain_fp.py \
    --config configs/dloc_jepa_fp.yaml --run-name FP_raster_interp                     # 主线
CUDA_VISIBLE_DEVICES=<卡B> conda run -n xfi --no-capture-output python dloc_csi_pretrain_fp.py \
    --config configs/dloc_jepa_fp_none.yaml --run-name FP_none_interp                  # BG2 对照
# 等卡空出，逐个跑：
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_pretrain_fp.py \
    --config configs/dloc_jepa_fp_onehot.yaml --run-name FP_onehot_interp              # BG3 对照
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_pretrain_fp.py \
    --config configs/dloc_jepa_fp_shuffled.yaml --run-name FP_shuffled_interp          # BG4 对照
```

注①：scene_mode 变体走 config（`configs/dloc_jepa_fp_{none,onehot,shuffled}.yaml`，逐键复制唯 scene_mode 不同）；shuffled 的场景错配在数据编排层实现、模型仍是 raster 结构。所有预训练 run 产物 ≈0.2GB/run，磁盘预算内。

```bash
# ---- 下游（等对应预训练完成；P=对应 ckpt 路径）
P=./dloc_checkpoints/FP_raster_interp/epoch_100.pth
# 主口径：raster 预训 + 正确 floorplan
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_finetune --pretrained $P --run-name FP_ft_raster
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_probe   --pretrained $P --run-name FP_probe_raster
# BG4 严格查表检测：raster 主线 ckpt + 评估期错配
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_probe --pretrained $P --scene-mode shuffled --run-name FP_probe_SHUFFLED
# BG2/BG3 对照（各配对应 ckpt；scene_mode 从 ckpt 内嵌 config 自动恢复）：
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_finetune --pretrained ./dloc_checkpoints/FP_none_interp/epoch_100.pth \
    --run-name FP_ft_none
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_finetune --pretrained ./dloc_checkpoints/FP_onehot_interp/epoch_100.pth \
    --run-name FP_ft_onehot
# scratch 下界（无预训练）：
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_scratch --run-name FP_scratch
# 划分对照与跨场景（预训练也需对应 split 重跑，如 FP_raster_loso）：
#   --split rand / loso / building（预训练与下游成对指定）
# 标签效率：--label-fraction 0.1/0.05/0.01（嵌套，各方法同样本）
```
- **D46 FP_ft_onehot 下游报错修复（2026-11-03，人工执行遇错，agent 修复+冒烟验证）**：`dloc_csi_downstream_fp.py` 的训练循环与 evaluate() 直接调 `encoder.scene(...)`、漏了 onehot 分支的 `scenario_id` 实参（预训练侧有 `forward_scene_grouped` 分支处理、下游复制减法时遗漏）→ `TypeError: OneHotSceneEncoder.forward() missing 1 required positional argument`。修复：抽 `scene_tokens_for(encoder, ...)` 统一两处调用（onehot 传 uniq 作 id，其余同前）；借 FP_onehot_interp 真实 ckpt 冒烟（2 步全链路）通过。**其余 run 均成功不受影响**（raster/shuffled/none 不走该分支）。人工只需重跑 FP_ft_onehot 一条命令（§11.6）。
- **D47 Phase B-v2 试点结果与判门（2026-11-03，人工执行 §11.6，结果目录 `dloc_eval_results/{FP_ft_raster, FP_probe_raster, FP_probe_SHUFFLED, FP_ft_none, FP_ft_onehot, FP_scratch}` + `dloc_checkpoints/FP_*`）**：
  - **定位误差总表（S-INTERP，mean/median 米 / %<1m）**：FP_ft_raster 3.97/3.50/6.0%；FP_probe_raster **3.71**/3.50/5.3%（全场最佳）；FP_probe_SHUFFLED 3.70/3.49/5.3%（错配评估）；FP_ft_none 4.00/3.65/4.9%；FP_ft_onehot 3.95/**3.44**/6.6%；FP_scratch 4.03/3.55/5.7%。
  - **判门：BG1 过；BG2/BG3/BG4 未过（同分布）**。BG1：raster SSL 健康（val ev 0.994、无塌缩、scene_std 0.15→0.75）；预训练整体弱正（ft raster 3.97 > scratch 4.03，probe raster 3.71 最佳）。BG2：ft 口径 3.97 vs 4.00（噪声内）。**BG3：onehot ≈ raster（median 反而略优 3.44 vs 3.50）——"id+AP 坐标"已吃满同分布可用的场景信息，栅格几何零净贡献**。**BG4：probe raster 3.71 vs 错配评估 3.70——逐位噪声级，定位头完全未使用 floorplan 内容**。
  - **机制诊断（预训练轨迹，信息量大）**：① P1 是有效的内容判别器——raster val_p1 0.199→**0.011**（几何→统计映射在同分布学到了）、onehot →0.0001（id 记忆，如预注册）、**shuffled 卡死 0.072（=聚合先验地板，从未下降）**—— shuffled-P1 的设计目的达成。② **错配 floorplan 主动伤害 SSL**：shuffled 预训 val ev 0.87-0.90 vs raster 0.994（互相冲突的几何先验污染上下文）。③ onehot SSL 后期退化（ev 0.98→0.82）。④ probe(3.71) < ft(3.97)：mirror 微调再次过适应（D39"丰富表征需更短适应预算"的又一例证）。
  - **同分布负结果的机理**：S-INTERP 下（i）97K 有标签样本已足以直接学 CSI→位置，floorplan 无增量信息；（ii）SSL 掩码频带可由同样本其他频带的带内相关性推出——floorplan 对主目标是冗余的（P1 是唯一需要几何的通路，且其受益可被 id 记忆替代）；（iii）池化 mean 头稀释场景 tokens。
  - **与预注册一致**：§11.5 预注册"同分布增益可能 modest（CSI 已隐含场景身份），价值主张在跨场景"。同分布已定性；**未跑的决定性轴 = LOSO/楼间**（新场景 CSI 无法携带环境几何 → floorplan 先验才有位置）。待人工决策：A 跑 LOSO/楼间 2×2（raster vs none 预训 + 零样本/10% 适配，~8-12h）；B 零训练成本头改造诊断（场景 token 不进池化、改 FiLM/拼接回归头，现有 ckpt 即可）；C SSL 任务改造（跨样本 masked-band 预测强制环境级知识，设计迭代）；D FP_probe_none 补全 BG2 probe 侧（~1-2h）。
- **D48 A+D 排程与实现（2026-11-03，人工批准"A+D"）**：① D = FP_probe_none（BG2 probe 侧补全，借现有 FP_none_interp ckpt，~1-2h）；② A = LOSO 2×2 决定性实验——新增 `configs/dloc_jepa_fp{,_none}_loso.yaml`（逐键复制唯 split=loso：SSL 语料 = 7 场景 89,328 样本，held-out jacobs_Aug16_3 贡献 0 样本）；`dloc_csi_downstream_fp.py` 新增 `--adapt-fraction X`（held-out 场景文件序**前缀连续条带**并入训练——与评估区空间不重叠，游走顺序保证；JSON 记录 adapt_fraction/n_adapted）。索引逻辑已验证（89,328/8,754；10% 适配 = 875 条连续块），1 步 GPU 冒烟通过。判定约定：raster 在零样本 probe 与 10% 适配双口径 < none → floorplan 跨场景先验成立；若双口径均不赢 → 跨场景亦证伪，转 C（SSL 任务改造）或调整叙事。零样本 probe 定义：held-out 场景贡献 0 训练样本、头仍在 7 场景上训练。命令见 §11.7。

### 11.7 D48 完整命令（复制即用；先 nvidia-smi 挑卡）

```bash
cd ~/dev/X-Fi/XRF55_HAR
# ---- D：BG2 probe 侧补全（~1-2h，借现有 interp ckpt）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_probe --pretrained ./dloc_checkpoints/FP_none_interp/epoch_100.pth \
    --run-name FP_probe_none
```

```bash
# ---- A：LOSO 预训练 ×2（双卡并行，~3-5h/run；held-out 场景零样本）
CUDA_VISIBLE_DEVICES=<卡A> conda run -n xfi --no-capture-output python dloc_csi_pretrain_fp.py \
    --config configs/dloc_jepa_fp_loso.yaml --run-name FP_raster_loso
CUDA_VISIBLE_DEVICES=<卡B> conda run -n xfi --no-capture-output python dloc_csi_pretrain_fp.py \
    --config configs/dloc_jepa_fp_none_loso.yaml --run-name FP_none_loso
# ---- A：LOSO 下游 ×4（等预训练完成）
PR=./dloc_checkpoints/FP_raster_loso/epoch_100.pth
PN=./dloc_checkpoints/FP_none_loso/epoch_100.pth
# 零样本 probe（held-out 场景 0 训练样本，头在 7 场景上训）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_probe --split loso --pretrained $PR --run-name FP_probe_raster_loso
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_probe --split loso --pretrained $PN --run-name FP_probe_none_loso
# 10% 适配微调（held-out 场景前缀条带并入训练，mirror 配方）
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_finetune --split loso --pretrained $PR --adapt-fraction 0.1 \
    --run-name FP_ft_raster_loso_adapt10
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_finetune --split loso --pretrained $PN --adapt-fraction 0.1 \
    --run-name FP_ft_none_loso_adapt10
```
- **D49 A+D 结果与判读（2026-11-04，人工执行 §11.7，结果目录 `dloc_eval_results/{FP_probe_none, FP_probe_raster_loso, FP_probe_none_loso, FP_ft_raster_loso_adapt10, FP_ft_none_loso_adapt10}`）**：
  - **D（BG2 probe 侧补全）**：FP_probe_none 3.74m vs FP_probe_raster 3.71m——噪声级，与 D47 一致；同分布 BG2 双口径至此完整定性：floorplan 内容零净贡献。
  - **A（LOSO，预注册决定性轴）**：零样本 probe **raster 4.76/4.74m vs none 4.98/5.14m（mean −4.4%、median −7.8%）——Phase B 首个正向信号**：未见场景上几何条件化表征迁移更好，预注册假设获得首个支持。10% 适配 ft 反而 none 大胜（7.46 vs 5.17）——**但该读数被已知配方混杂污染**：两场适配 ft 都比各自的零样本 probe 更差（7.46>4.76；5.17>4.98），mirror 恒定 lr×100ep 全解冻再次"过写"预训练表征（D39 模式第三次复现；表征越丰富越易被侵蚀 → raster 受害更重）。适配实验当前无法度量 floorplan 的适配价值。
  - **LOSO 预训练健康**（BG1-LOSO 过）：raster P1 train 0.27→0.0008、scene_std 0.55、无塌缩；none ev 0.997。附注：raster 的 SSL val（ev 0.94）持续劣于 none（0.997）——场景条件化使 SSL 主任务更难，但其表征零样本迁移更好；又一例"SSL 指标 ≠ 下游价值"（D31 先例）。
  - **缺口与下一步（待人工决策）**：干净的适配读数缺失——**fp_probe + adapt-fraction**（冻结 encoder、只训头于 7 场景+875 目标场景样本，无表征侵蚀）× raster/none ≈ 各 1-2h，是"floorplan 是否帮助未见场景适配"的决定性读数；另可选楼间 holdout（jacobs↔atkinson，4AP→3AP 零填充机制已就位）作更强跨楼型检验。效应量注记：零样本优势 0.2-0.4m（基线 4.8m 的 4-8%）真实但温和，且单场景 LOSO 限制外推声明强度。
- **D50 冻结适配结果与 Phase B-v2 试点总结论（2026-11-04，人工执行，结果目录 `dloc_eval_results/FP_probe_{raster,none}_loso_adapt10`）**：
  - **冻结适配（只训头，无表征侵蚀）**：raster 5.46/5.55m（%<1m **6.8%**）vs none 4.97/5.24m（3.1%）——mean/median 上 none 反超（适配把 raster 的零样本优势反转：4.76→5.46 劣化、none 持平 4.98→4.97）；唯一 raster 占优的是 %<1m 翻倍（6.8% vs 3.1%）但伴随 p90 恶化（6.55→8.69，误差分布双极化——875 目标样本教会头"局部尺度"却也引入新的大误差）。
  - **LOSO 全景表（held-out jacobs_Aug16_3，mean/median m）**：零样本 raster **4.76/4.74** < none 4.98/5.14（唯一稳定正向，−4.4%/−7.8%）；冻结适配 none 4.97 < raster 5.46；全解冻适配（混杂）none 5.17 < raster 7.46。
  - **预注册判定兑现**：按 D48 约定"冻结适配下反超 → 跨场景整体证伪"——零样本正信号（4-8%）未能存活到适配协议；**floorplan 先验的可用价值当前局限于零样本迁移**，适配场景下无增益甚至有害（两种适配协议一致）。
  - **试点总结论（诚实版）**：① 机制层——P1 几何→统计通路真实存在且可判别（shuffled 卡死地板、raster 同分布学到、onehot 走 id 记忆捷径）；场景条件化表征的**零样本跨场景迁移**显著更好；② 价值层——同分布零贡献（BG2/3/4 未过）、适配负贡献（D50），可用增益仅限"零标签跨场景"一档；③ 效应量 4-8% 真实但温和，单场景 LOSO 限制外推强度。
  - **决策分支（待人工）**：C = SSL 跨样本任务改造（同场景另一样本的 floorplan+CSI 预测本样本被掩频带——强制环境级知识，对症 D47 机理：带内相关性让 floorplan 对主目标冗余；设计+实现+预训+下游 ≈ 1-2 天）；或 B 残项 = 场景感知头诊断（FiLM/拼接替代池化，现有 ckpt 零预训成本 ~2h）；或叙事定稿 = "零样本迁移价值 + 机制研究"收笔 Phase B、floorplan 主战场移交多数据集扩量（H-WILD/WILD-v2/5G-NR 张量桩已就位）与 XRF55 迁移章。
- **D51 B 残项实现：场景感知头诊断（2026-11-04，人工批准"B 先行"）**：`dloc_csi_downstream_fp.py` 新增 `--head-arch pool|split|film`（pool=现行逐位一致；split=CSI/场景分池化各 LN 拼接→Linear，消除全局 mean 稀释；film=场景池化向量生成 (γ,β) 逐维调制 CSI 池化特征）。film 头 2 步冒烟通过；json 新增 head_arch 字段。**实验矩阵（LOSO 冻结适配 10%，4 run ≈4-8h 单卡）**：{raster,none}×{split,film}。**预注册判读**：同头口径下 raster < none（mean/median 反转 D50 的 5.46 vs 4.97）→ 池化稀释即阻塞点，修复在头侧、C 优先级降；同头下 raster 仍劣 → 池化假说排除、C（SSL 跨样本任务改造）为唯一出路。命令见 §11.8。

### 11.8 D51 诊断命令（复制即用；单卡顺序 4-8h）

```bash
cd ~/dev/X-Fi/XRF55_HAR
PR=./dloc_checkpoints/FP_raster_loso/epoch_100.pth
PN=./dloc_checkpoints/FP_none_loso/epoch_100.pth
for H in split film; do
  CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
      --method fp_probe --split loso --pretrained $PR --adapt-fraction 0.1 --head-arch $H \
      --run-name FP_probe_raster_loso_adapt10_$H
  CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
      --method fp_probe --split loso --pretrained $PN --adapt-fraction 0.1 --head-arch $H \
      --run-name FP_probe_none_loso_adapt10_$H
done
```
- **D52 B 残项结果与池化假说排除（2026-11-04，人工执行 §11.8）**：LOSO 冻结适配 10%，mean/median m（%<1m）——pool（D50 基线）raster 5.46/5.55（6.8%）vs none 4.97/5.24（3.1%）；**split** raster 5.61/5.64（5.7%）vs none 4.97/5.24（3.1%）；**film** raster 6.51/6.45（6.3%）vs none 4.97/5.24（3.1%）。**判读：① 池化稀释假说排除**——给头更多场景通路（split）甚至更强调制能力（film）反而单调劣化 raster（5.46→5.61→6.51），none 三头逐位一致（4.97/5.24/7.16/3.1%——n_scene=0 时 split/film 结构性退化，实现自洽验证通过）。② 机理修正：适配失败模式不是"信息被稀释"而是**捷径过拟合**——场景 token 是头在目标标签可用时最有吸引力的记忆捷径（875 条适配样本=单一空间条带，按场景向量记忆条带特化、泛化到条带外即失败），场景通路越大捷径容量越大、泛化越差（film 最差）。③ %<1m 在三种头下一致偏 raster 约 2×（6.8/5.7/6.3 vs 3.1/3.1/3.1）——条件化表征在"近距离精确预测"档位确有真实优势，但伴随重尾。
  - **按 D51 预注册兑现：池化排除 → C 为唯一出路（在 DLoc-LOSO 评估轴内）**。但建议权衡：适配失败已三种协议×三种头一致（捷径过拟合机理清楚），C（跨样本 SSL）改变的是预训练目标的信息含量，不直接改变适配期的捷径结构——其期望收益主要在放大零样本优势，评估轴仍是已三连败的 LOSO 适配。**候选路线（待人工）**：(a) C 跨样本 SSL 改造（1-2 天，机制补完）；(b) 楼间 holdout（jacobs↔atkinson，跨楼型 gap 远大于同楼 LOSO，代码就位 8-14h，floorplan 假设的更强检验场）；(c) 收笔 DLoc 迭代，叙事定稿为"零样本迁移价值（4-8%）+ 捷径过拟合机理 + P1 判别器"，floorplan 主战场移交多数据集扩量（跨数据集几何 gap 结构性地大，是 floorplan 条件性的真正主场）与 XRF55 迁移章。
- **D53 (b) 楼间 holdout 排程与实现（2026-11-05，人工批准路线 b）**：新增 `configs/dloc_jepa_fp{,_none}_building.yaml`（逐键复制唯 split=building）。**修正 dloc_data.py 建筑划分缺陷**：atkinson 原也被截 90%（50,755）——atkinson 从不进训练、无泄漏之虞，改为全量入测 56,395（assert 已验证）。语料：jacobs 5 场景 90% 块 46,452（全 4AP）→ 测 atkinson 3 场景 56,395（全 3AP，零填充机制就位）；P1 表 atkinson 行 = jacobs 聚合（跨楼迁移诊断）。**与 LOSO 的关键差异**：跨楼型 gap（布局风格/房间尺寸/材质）≫ 同楼换日期，且 one-hot 场景 id 对未见楼**结构性失效**（id 嵌套未训）——故对照只设 raster vs none（shuffled-building 留作 raster 胜出后的加强检验）。**预注册判读**：跨楼零样本 raster < none 且冻结适配不反转 → floorplan 跨楼型先验成立（Phase B 正向结论升级）；零样本即无差异 → 跨场景证伪扩展到跨楼型，转 C 或收笔（D52 路线）。评估规模注记：56K 测试样本，统计力远强于 LOSO 的 8.7K。命令见 §11.9。

### 11.9 D53 命令（复制即用；预训练 ~1.5-2.5h/run（语料 46K=91 步/ep），双卡并行；下游 56K 测试集评估稍慢）

```bash
cd ~/dev/X-Fi/XRF55_HAR
# ---- 预训练 ×2（双卡并行）
CUDA_VISIBLE_DEVICES=<卡A> conda run -n xfi --no-capture-output python dloc_csi_pretrain_fp.py \
    --config configs/dloc_jepa_fp_building.yaml --run-name FP_raster_building
CUDA_VISIBLE_DEVICES=<卡B> conda run -n xfi --no-capture-output python dloc_csi_pretrain_fp.py \
    --config configs/dloc_jepa_fp_none_building.yaml --run-name FP_none_building
# ---- 下游 ×4（等预训练完成；冻结适配为准——全解冻适配已被 D50 定性为配方病，不再跑）
PR=./dloc_checkpoints/FP_raster_building/epoch_100.pth
PN=./dloc_checkpoints/FP_none_building/epoch_100.pth
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_probe --split building --pretrained $PR --run-name FP_probe_raster_building
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_probe --split building --pretrained $PN --run-name FP_probe_none_building
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_probe --split building --pretrained $PR --adapt-fraction 0.1 \
    --run-name FP_probe_raster_building_adapt10
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python dloc_csi_downstream_fp.py \
    --method fp_probe --split building --pretrained $PN --adapt-fraction 0.1 \
    --run-name FP_probe_none_building_adapt10
```
- **D54 楼间 holdout 结果与 Phase B-v2 总判读（2026-11-05，人工执行 §11.9，结果目录 `dloc_eval_results/FP_probe_*_building*` + `dloc_checkpoints/FP_*_building`）**：
  - **结果总表（56K 测试样本，mean/median m / %<1m）**：零样本 raster 6.98/7.27（**0.0%**）vs none **5.22/5.46（2.0%）**——零样本 raster 反而**差 34%**、%<1m 精确为 0（56,395 样本无一 <1m）；适配 10% raster 2.28/2.18（14.0%）vs none 2.33/2.17（13.4%）——**统计平局**（双方都从零样本大幅跃升：6.98→2.28、5.22→2.33）。预训练健康（raster P1 0.49→0.0008、scene_std 0.36、ev 0.97；none ev 0.99）。
  - **判读：预注册"零样本即无差异→证伪"兑现且更强——不是无差异而是反向**。同楼 LOSO 的零样本优势（+4-8%）在跨楼完全反转：场景编码器学到的是 jacobs 专属的"几何→传播"正则（墙体/材质/风格），套到布局风格不同的 atkinson 上产生系统性误偏（%<1m=0 即其预测分布整体偏移的证据）；而 none 无先验、不犯这个错。适配后两者趋同——875 条目标标签足以让头绕开/覆盖误偏先验，floorplan 既无增益也无伤害。
  - **Phase B-v2 试点最终图景（三轴完整）**：同分布零贡献（BG2/3/4，D47）→ 同楼换日期零样本 +4-8% 但适配即失（D49/D50）→ 跨楼零样本 −34%、适配平局（本条）。机理链完整：**几何→传播映射是"楼型特定"的——学得会、带不走**；2 栋楼的环境多样性不足以学出可跨风格迁移的几何先验。
  - **最终建议（c 收笔）落地依据已齐**：DLoc 轴的信息量榨干（三轴×协议×头结构一致）；C（跨样本 SSL）的前提假设（环境级知识可跨楼迁移）被本条直接削弱；floorplan 条件性的真正主场 = **多数据集扩量**（H-WILD/WILD-v2/5G-NR 4+ 环境风格、张量桩已就位——环境多样性才是"学得会且带得走"的结构性前提，且与导师基础模型方向天然对齐）与 XRF55 迁移章。叙事素材完整：机制研究（P1 判别器/场景条件化表征/捷径过拟合/楼型特定先验）+ 诚实的边界刻画，本身即论文可用内容。

## 12. Phase PC：CSI + 三维点云条件化 CSI-JEPA（2026-11-27 启动，方案已批准并实施）

### 12.1 转向动机与决策记录（D55）

Phase B-v2 收官（D47–D54）证伪 2D floorplan 条件化后，按最终建议转向**三维环境点云**：
模型输入 = CSI + 环境三维点云（环境建模用，非人体点云），方法对齐 WWM（arXiv:2603.25216，
Point-BERT 式原生 3D token）的架构精神，tokenizer 取 **Point-MAE 式连续 patch**（跳过
dVAE——dVAE 留二期消融；Sonata（CVPR'25）的几何 dropout 与双目标作为借鉴，见 §12.3）。
不做 2D 投影（JEPA-MSAC 路线弃用）；不做室外数据集（ViWi/Raymobtime 室内无点云已核实弃用；
MM-Fi LiDAR 为人体裁剪已实测排除）。**用户决策**：下游任务 = 定位（HAR 受限于生成数据暂
不可行；不做 CSI 预测）；带宽双口径（narrow=10rooms 同款 256×30kHz=7.68MHz；wide=256×
390.625kHz≈100MHz，同 solve 顺带写出两口径）；人体遮挡保留 + config 开关；sionna_gen 从
DLoc 对齐改为 **dataset_10rooms 对齐**（3.5GHz/单 TX-SISO/轨迹快照/人体/run.json 逐键同构）。

### 12.2 数据与生成（交付用户在其他机器执行）

- **dataset_10rooms 本地消费**：`XRF55_HAR/build_rooms10_cache.py`——每房间 80 帧 lidar
  NPZ（xyz_m 世界坐标）逐体素(0.1m)中位数融合，体素被 ≥50% 帧观测才保留（行人天然滤除：
  实测 room1 单帧 29.2 万点 → 静态 10,561 点；bbox 精确=房间内尺寸）→
  `data/rooms10_cache/env_pc_room<k>.npz`（xyz + FPS 2048 + bbox）+ manifest.json。
  radio/csi.npz 不复制，消费层直读。
- **大规模库（目标 1000–5000 场景）**：`sionna_gen/` rooms10 布局——scene_generator 增
  轨迹生成（`trajectory.py` 解析直线/折线/平滑随机游走 + 自由空间避障，seeded 确定性）、
  env_pc 导出（`pointcloud_exporter.py` mesh 表面采样 40960 点 + FPS 2048）、人体遮挡
  （`human_occluder.py` 8 段轮廓 mesh + XML transform 注入、逐快照 solve——sionna-rt 2.2
  不暴露路径折点坐标（`paths.interactions` 只给物体索引），场景内遮挡是唯一物理精确实现；
  人 solveA(batched 480 RX)+T 次逐快照 solve，`--human-frac` 按场景种子定开关）、rt_runner
  双带宽输出、sanity_check 9 项体检。产物与 10rooms 同构 → `csi_jepa/pc_data.py` 一套代码
  读两库。**运行手册与环境自检见 SIONNA_PIPELINE.md 顶部 Phase PC 节**（关键：drjit 需
  LLVM≥17 共享库，本机 CUDA 后端 init 空转 → CPU llvm 后端冒烟可用
  `CUDA_VISIBLE_DEVICES="" DRJIT_LIBLLVM_PATH=<env>/lib/libLLVM-17.so`）。
- **本机冒烟记录（CPU llvm 后端，`sionna_gen/smoke_rooms10.yaml`：6 快照×50 样本）**：
  全链路 5s/场景；sanity 9 项全 PASS（NMSE≈−SNR 精确、
  env_pc/bbox/轨迹自由空间通过）；人体开路径通过（系数改变、human_center 正确、本 6 快照
  恰无人挡 LOS）；双口径验证（primary wide 390625 / other narrow 30000）。修复 3 bug：
  `_band_freqs` 参数名、`_truncate` 路径数<26 未补零、`--bandwidth` 误改 cfg.delta_f_hz
  污染另一口径。

### 12.3 模型与训练栈（csi_jepa 组合扩展，原文件零改动）

```
PointPatchTokenizer   FPS 中心（确定性首点=距质心最远）+ kNN 分组（非学习，逐场景预分组缓存
                      PatchProvider，与 DLocRasterBuilder 同模式）+ Mini-PointNet per-patch
                      embed + 度量式位置编码 MLP(中心 xyz 按 bbox 归一化到 [-1,1])；
                      geo_dropout（Sonata）：训练期以 p 置零中心坐标——防绝对位置记忆捷径
PCSIJEPA              [pc 64; csi 8] = 72 token 单 encoder（8×PreLNBlock 256/4/1024 + 末端 LN
                      + CSI mask_token）；CSI tokenizer (2,256) patch(2,32)→grid(1,8)，
                      channel_std 模型内 buffer；scene_tokens 直通入口（分组编码再 gather）；
                      csi_only_view()/full_view() 供两种 EMA 目标；6.42M + predictor 2.13M
对照组                scene_mode = pc | none | shuffled（错配检测）| onehot（id+度量 pos 查表对照）
EMA 目标              target_mode = csi_only（默认，Phase B 验证设计）| dual（Sonata 式，pc 位置
                      也进潜空间预测——D47 场景恒定输出风险，仅作对照消融）
物理辅助              P1：池化 pc tokens→逐(TX,8 频带) mean|CSI|（无参数 LN 两侧 λ0.3 ramp5）；
                      P2：路径统计 3 维（标准化域，config 门控默认关）；center_aux（Point-JMAE
                      式被 scene_token_dropout 掩掉的 patch 中心预测，默认关）
二期备选              dVAE 与 MaskClu 聚类目标（离散化两档）、Point-M2AE 多尺度、Sonata 多阶段
                      教师自蒸馏、Matterport 真实网格进生成管线
```

新文件：`csi_jepa/{pointcloud,pc_data}.py`、`pc_csi_pretrain.py`、`pc_csi_downstream_fp.py`、
`build_rooms10_cache.py`、`configs/pc_jepa_{base,none,onehot,shuffled}.yaml`、
`configs/pc_eval_fp_mirror.yaml`、`sionna_gen/{trajectory,human_occluder,pointcloud_exporter}.py`
+ smoke yaml×2。数据层 `pc_data.py`：PCSceneCorpus（跨源场景表）+ PCDataset（逐快照样本、
场景级惰性缓存 + FIFO 淘汰）+ interp/loso 划分（逐场景轨迹前缀块 90/10 主口径）+ 标签效率
嵌套抽样。

### 12.4 实验矩阵与判门（预注册）

| 门 | 判据 |
|:--|:--|
| PG1 SSL 健康 | ztgt_std>0.1、scene_std 存活、P1 下降 |
| PG2 条件化增益 | pc > none（同分布定位，probe/ft 双口径） |
| PG3 成色门（核心） | pc > onehot；shuffled 评估期错配检测 |
| PG4 几何特异性 | pc > shuffled 预训 |
| PG5 跨场景泛化（价值主场） | leave-rooms-out：零样本 probe + 10% 适配，pc vs none |
| PG6 消融 | 干净几何(mesh 采样) vs 传感几何(lidar 融合)；宽带↔窄带互迁；人体 on/off；geo_dropout；target_mode dual |

### 12.5 命令手册（训练由人工执行；先 nvidia-smi 挑卡）

### 12.5b 生成库时代首轮实验矩阵（D56/D57 后生效；主语料 = sionna 2500 场景 1.08M 快照）

规模与预算（D57 实测，2026-11-28）：1 epoch = 2002 步@b512 = **12 分钟**（2.8 it/s，
显存 13.4/32G），100 epochs = 20h 过长。**采纳 epochs=20**（~4h/run）：单 epoch 冒烟
（PC_sionna_ep1smoke，✅ 已跑）后 val ev 已达 0.996、ztgt_std 0.85——大语料下 SSL 每个
epoch 的信息量远超 10 房间版，20 epochs ≈ 2000 万样本视图，充足；且四组同 epochs 可比。
三卡并行 → 预训练 wall time ≈ 4h。速度旋钮（可选）：`data.num_workers` 4→8、
`data.batch_size` 512→1024（显存余 19G）。⚠️ epochs=20 < save_every_epochs=25 →
**不产 epoch_XXX.pth 快照，下游一律用 `last.pth`**（= 第 20 epoch 终态，与 mirror 配方
last-model headline 口径一致）。dataset_10rooms 角色变更（D57）：不再作主预训练语料，
转为 ①**跨生成家族迁移目标域**（PG5 加强版）②管线快速验证（100 epochs 12 分钟）
③PG6"传感几何 vs 干净几何"消融素材（lidar 融合 vs usda 真值）。

**① 预训练 ×4（三卡并行，~4h）**：
```bash
cd ~/dev/X-Fi/XRF55_HAR
CUDA_VISIBLE_DEVICES=<卡A> conda run -n xfi --no-capture-output python pc_csi_pretrain.py \
    --config configs/pc_jepa_base.yaml --epochs 20 --run-name PC_pc_sionna
CUDA_VISIBLE_DEVICES=<卡B> conda run -n xfi --no-capture-output python pc_csi_pretrain.py \
    --config configs/pc_jepa_none.yaml --epochs 20 --run-name PC_none_sionna
CUDA_VISIBLE_DEVICES=<卡C> conda run -n xfi --no-capture-output python pc_csi_pretrain.py \
    --config configs/pc_jepa_onehot.yaml --epochs 20 --run-name PC_onehot_sionna
# 第四组等任意卡空出：
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_pretrain.py \
    --config configs/pc_jepa_shuffled.yaml --epochs 20 --run-name PC_shuffled_sionna
```

**② 下游定位（PG2/PG3/PG4 判门；等对应预训练完成；`P=` 用 last.pth）。**D59 实测：probe ~5 min/epoch、ft ~10 min/epoch——config 默认 100 epochs 过长（probe 8.3h / ft 17h），**采纳 --epochs 20**（probe ~1.7h / ft ~3.3h；五方法同协议可比，理由同 D57：1.08M 样本下头部收敛快）：
```bash
cd ~/dev/X-Fi/XRF55_HAR
P=./pc_checkpoints/PC_pc_sionna/last.pth
PN=./pc_checkpoints/PC_none_sionna/last.pth
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_downstream_fp.py \
    --method fp_probe    --pretrained $P --epochs 20 --run-name PC_probe_sionna
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_downstream_fp.py \
    --method fp_finetune --pretrained $P --epochs 20 --run-name PC_ft_sionna
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_downstream_fp.py \
    --method fp_probe --pretrained $P --scene-mode shuffled --epochs 20 --run-name PC_probe_SHUFFLED_sionna
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_downstream_fp.py \
    --method fp_scratch --epochs 20 --run-name PC_scratch_sionna
# BG2 probe 侧补全（对照 none 组）：
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_downstream_fp.py \
    --method fp_probe --pretrained $PN --epochs 20 --run-name PC_probe_none_sionna
```

**③ PG5 跨场景（零样本 + 10% 适配；预训练与下游成对换 split）**——重训两组
（raster/none × loso），下游 `--split loso` + `--test-scenes scene_0 scene_500`、
适配 = fp_probe 加 `--adapt-fraction 0.1`（held-out 场景轨迹前缀条带，机制同 Phase B）。

**④ 跨生成家族迁移（D57 角色①；等 ① 完成后）**：sionna 预训练 ckpt 在 10 rooms 上
评估定位（语料切换由 `--rooms10-root ../3D_dataset/dataset_10rooms` 显式给出）：
```bash
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_downstream_fp.py \
    --method fp_probe --pretrained $P --rooms10-root ../3D_dataset/dataset_10rooms \
    --config configs/pc_eval_fp_mirror.yaml --epochs 20 --run-name PC_probe_sionna2rooms10
# 对照 = 10 房间自训（§12.5a）与 none-sionna 同测（隔离"点云先验"与"语料量"两个因子）
```

### 12.5a 首轮小实验（10 房间对照版，保留）：{pc, none, onehot} 预训练 ≈ 数小时/run
```
CUDA_VISIBLE_DEVICES=<卡A> conda run -n xfi --no-capture-output python pc_csi_pretrain.py \
    --config configs/pc_jepa_base.yaml --run-name PC_pc_interp
CUDA_VISIBLE_DEVICES=<卡B> conda run -n xfi --no-capture-output python pc_csi_pretrain.py \
    --config configs/pc_jepa_none.yaml --run-name PC_none_interp
# onehot/shuffled 等卡空出依次跑（configs/pc_jepa_{onehot,shuffled}.yaml）
# ---- 下游定位（P=对应 ckpt；mirror 配方统一 last-model headline）
P=./pc_checkpoints/PC_pc_interp/epoch_100.pth
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_downstream_fp.py \
    --method fp_probe    --pretrained $P --run-name PC_probe_pc
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_downstream_fp.py \
    --method fp_finetune --pretrained $P --run-name PC_ft_pc
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_downstream_fp.py \
    --method fp_probe --pretrained $P --scene-mode shuffled --run-name PC_probe_SHUFFLED
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python pc_csi_downstream_fp.py \
    --method fp_scratch --run-name PC_scratch
# 跨场景（PG5）：预训练与下游成对换 --split loso --test-scenes room3
```

### 12.6 冒烟验证记录（Phase 5，agent 执行，产物已清理）

- **模型级（CPU）**：72 token 前向/一步梯度/EMA 钉 eval（momentum 0.996）/strict 往返/
  geo_dropout 训练态随机性 ✓。
- **脚本级（GPU0，真实 10 房间数据，2 batch×1 epoch）**：5 个预训练 config
  {pc,none,onehot,shuffled,dual} 全通——loss 0.26–0.60 有限、ztgt_std 0.26–0.62（>0.1）、
  scene_std 0–0.55、val ev 0.42–0.73；下游三路径 {fp_probe, fp_scratch, shuffled 错配} 全通
  + results.json schema 完整（shuffled 与 probe 结果不同 = 错配检测生效）。
- **冒烟揪出并修复 5 bug**：① pretrain `provider.get(k, corpus_env(key))` 变量名笔误；
  ② forward_context 在 none 模式返回 tuple；③ `_FullView.forward` 漏 pc 分支拼接（dual
  目标塌成 8 token）；④ onehot 查表把 per-sample inv 当场景 id（应传 uniq id）；⑤
  **`scene_tokens_for`/`scene_grouped_inputs` 用场景 id 当批内位置索引 batch['scene_key']——
  批内前段全为 room1 时所有唯一行拿到 room1 点云**（正确做法 = 按 corpus.scenes[int(u)] 取
  key；此 bug 曾让 probe(5.97m) 差于 scratch(2.80m)、shuffled 逐位同 probe——修复后
  shuffled≠probe）。另 PCSIJEPA.forward 补 scene_tokens 直通入口（FPCSIJEPA 同模式）。
- 原文件零改动核实：csi_jepa/model.py、floorplan.py、dloc_*、jepa_*、X_Fi*.py、utils.py、
- **D56 生成库到位 + 接入（2026-11-28，239 机器产出）**：2500 场景 / 22GB（`sionna_dataset/dataset/`，rt_timing.csv 2500 行：人体场景 529 个 =21%、solve_s 中位 16.9s）。抽样 QC 12 场景产物齐全；csi (480,256)+est(4,480,256) tiers[0,10,20,30]、env_pc (40960→FPS 2048)、sidecar p1(1,8)/p2(3) 均与协议一致；LOS 分布健康（40 场景抽样：全零 LOS 12 / 全 LOS 20 / 中位 99%——场景间遮挡差异大，是条件化的信息源）。**接入修复一处混源 bug**：PCSceneCorpus 的 rooms10 在 config 未写 rooms10_root 时仍被默认包含（2510 场景=rooms10+2500）——加 `include_rooms10` 显式闸门（缺省=是否显式给出 rooms10_root），修复后主线语料 = 纯 sionna 2500 场景（interp 1,080,000/120,000）。生成库主语料预训练+下游冒烟通过（ztgt_std 0.82、scene_std 0.24、val ev 0.30）。4 份 pc_jepa config 与 eval config 已切至 sionna 主语料（rooms10 显式打开才混入）。
  run.py、validate_all.py、XRF55_Dataset.py、build_dloc_cache.py 均未触碰（git diff 确认）。
- **D58 预训练四组完成（2026-11-29，人工执行 §12.5b①）**：{pc,none,onehot,shuffled} × 20 epochs 全部完成（~4h/组，产物 `pc_checkpoints/PC_*_sionna/last.pth`——如预告无 epoch_XXX 快照）。**PG1 全过**：ztgt_std 终值 pc 1.03 / none 1.49 / onehot 1.03 / shuffled 1.04（>>0.1 无塌缩）、val ev 0.994–0.996、P1 0.46→0.331（ramp 后平台）。**与 Phase B 的一个诚实差异**：shuffled 预训组未复现 D47 的"错配污染"（val ev 0.9958 vs pc 0.9960，P1 也同降至 0.3307）——机理：程序化场景同族（同为 ~10m 盒子配方），错配几何仍是"合理房间"，冲突远小于 DLoc 真楼跨型；且本管线 P1 目标=错配场景自身统计（env→stats 恒可学）。**含义：预训练侧的 shuffled 对照区分度弱化，成色判定主战场在下游评估期错配（--scene-mode shuffled，c）与 onehot 对照（PG3）**；场景_std 观察值 pc 0.127 < onehot 0.287（pc tokens 更平滑，非异常）。下一步 = §12.5b② 下游定位五条。
- **D59 下游定位第一批结果与判门（2026-11-29，人工执行 §12.5b②，epochs=20；test=120,000 快照）**：
  | 条目 | mean m | median m | %<1m |
  |:--|:--|:--|:--|
  | PC_probe（pc，冻结） | 3.86 | 3.81 | 3.4% |
  | **PC_ft（pc，全解冻）** | **1.19** | **0.97** | **51.6%** |
  | PC_probe_SHUFFLED（评估期错配） | 4.29 | 4.18 | 3.1% |
  | PC_scratch（随机初始化同配方） | 1.79 | 1.52 | 29.4% |
  | PC_probe_none（冻结） | 4.09 | 4.01 | 3.2% |
  **判门**：**PG2 过（方向）**——probe pc 3.86 < none 4.09（mean −5.6%），幅度 modest 与预注册一致（CSI 已隐含场景身份，同分布增益本就不该大）。**评估期错配首现正向信号（对比 Phase B D47 的逐位噪声）**：错配使 probe 3.86→4.29（+11%）——定位头确实在消费 pc tokens 的几何内容，不是摆设。**SSL 预训练红利大**：ft(pc) 1.19 vs scratch 1.79 = **误差 −33%**、%<1m 51.6% vs 29.4%（+22pp）——大语料下"从零 vs 预训练"差距显著（Phase A G1 的点云版复现）。probe(3.86) ≪ ft(1.19)：冻结表征的定位信息不可线性直读，需适配——与 Phase B"probe 低估表征质量"一致。**PG3/PG4 待补**（对应下游未跑）：PG3 需 PC_ft_onehot（对照 PC_ft_sionna 1.19）；PG4 需 PC_shuffled_sionna 预训组的下游（shuffled 预训侧区分度已弱化，见 D58，以下游为准）。**下一批命令**：`fp_finetune --pretrained ./pc_checkpoints/PC_onehot_sionna/last.pth --epochs 20 --run-name PC_ft_onehot_sionna`、`fp_probe --pretrained ./pc_checkpoints/PC_onehot_sionna/last.pth --epochs 20 --run-name PC_probe_onehot_sionna`、`fp_finetune --pretrained ./pc_checkpoints/PC_shuffled_sionna/last.pth --epochs 20 --run-name PC_ft_shuffledpre_sionna`。
- **D59b shuffled-pretrain 下游报错修复（2026-11-29，人工执行遇错，agent 修复+验证）**：`PC_ft_shuffledpre_sionna` 启动即 AssertionError——shuffled 预训 ckpt 内嵌 config 的 `scene_mode: shuffled` 被下游原样透传给 `PCSIJEPA`（其只接受 pc/onehot/none）。修复：`pc_csi_downstream_fp.py` 架构加载处把嵌入值 'shuffled' 归一化为 'pc'（shuffled 只描述训练期数据置换，模型本体是 pc 结构；已用真实 ckpt CPU strict 加载验证）。**同因排查**：预训练脚本侧构建时本就做了同款归一化（scene_mode='pc' if == 'shuffled'），故四组预训练不受影响；onehot ckpt 的嵌入值合法，前两条命令不受影响。人工只需重跑第三条命令。
- **D60 PG3/PG4 终判：同分布轴正式证伪（2026-11-29，人工执行）**：
  | 条目 | mean m | median m | %<1m |
  |:--|:--|:--|:--|
  | PC_ft_onehot（PG3 对照） | **1.14** | **0.92** | **55.5%** |
  | PC_ft（pc） | 1.19 | 0.97 | 51.6% |
  | PC_ft_shuffledpre（PG4） | 1.19 | 0.98 | 51.4% |
  | PC_probe_onehot | 4.02 | 3.93 | 3.4% |
  **PG3 未过**：onehot ft 1.14m ≤ pc ft 1.19m（onehot 反而略优 −0.05m / %<1m +3.9pp）——同分布下游"场景 id 查表"已吃满全部可学信息，点云几何零净贡献；probe 侧 pc 3.86 < onehot 4.02（−4%）但同处冻结不可直读区间。**PG4 未过（平局）**：shuffledpre ft 1.19 = pc ft 1.19——与 D58 机理一致（同族语料错配无冲突，shuffled 预训≈pc 预训）。**与 Phase B-v2 的镜像**：同分布轴第二次证伪（BG3→PG3），"CSI+坐标在 120 万同族样本上直接可学、id 查表已够"的结构性原因不变。**仍站得住的正向证据**：评估期错配 +11%（D59，pc tokens 被真实消费）与 ft vs scratch −33%（SSL 红利）——但均不构成"点云优于 id"。
  **下一步改序（等价于 Phase B 的 c→主场迁移逻辑）**：同分布轴已两次榨干，**④ 跨生成家族迁移（sionna→rooms10）升为下一个决定性实验**（零新预训练，直接复用 PC_pc_sionna/PC_none_sionna ckpt）——跨家族时 id 查表结构性失效（10 rooms 的 id 未在预训练词表内；pc 的几何 patch 编码对任何新几何仍有效），是 pc 应当赢的第一个战场；③ 族内 loso 降级（2500 同族场景留 2 个的泛化 gap 结构性地小，弱检验）。判定预注册：④ 中 pc-probe ≥ none-probe（零样本）→ "几何先验带得走"成立；pc-ft ≥ none-ft → 适配增益。
- **D61 ④ 跨生成家族迁移结果：平局（2026-11-29，人工执行）**：sionna 预训 ckpt 零样本迁到 10 rooms（头在 rooms10 train 块 4320 样本上训、test 块 480 上测）——PC_probe_sionna2rooms10 mean 2.87m / median 2.85 / %<1m 9.2% vs PC_probe_none2rooms10 **2.88 / 2.84 / 8.8%**：差 1cm，噪声内平局。**预注册判读兑现为"未支持"**：pc ≥ none 在字面上成立（2.87≤2.88）但幅度无意义——"几何先验带得走"未获证据；同时 pc 支路也没伤害迁移（结构上 pc tokenizer 对任意新几何可用，与 onehot 的词表外随机 embedding 形成机制差异，但该差异未转化为精度）。逐房间看两者互有胜负（room10: 1.29 vs 1.86；room4: 2.68 vs 2.17）。**Phase PC 预注册矩阵现状**：PG1✓ PG2✓(modest) PG3✗ PG4✗ ④平局——环境条件化在"同分布"与"跨家族"两个轴上都未显示精度价值，尽管 D59 错配 +11% 证明 tokens 被消费。**判读的关键缺口**：2.87m 是"家族迁移退化"还是"4320 样本本来就只买得到这个水平"？无 10 rooms 本域参照无法归因——§12.5a 本域参照（10 房间原生预训练+下游，预训练仅分钟级）升为下一步；机制杠杆（P2 路径统计辅助、geo_dropout、干净 vs 传感几何）列 PG6 待人工决策。
- **D62 本域参照排程（2026-11-29，D61 的归因缺口）**：新增 `configs/pc_jepa_rooms10{,_none,_onehot}.yaml`（逐键复制唯 scene_mode；rooms10 本域 4320 快照、预训练 100 epochs 仅 ~12 min）。命令（预训练三组三卡并行 + 下游 probe 各一条，下游默认 100 epochs——rooms10 上 8 步/epoch，全程分钟级）：预训 `pc_csi_pretrain.py --config configs/pc_jepa_rooms10{,_none,_onehot}.yaml --run-name PC_{pc,none,onehot}_rooms10`；下游 `pc_csi_downstream_fp.py --method fp_probe --pretrained ./pc_checkpoints/PC_<组>_rooms10/last.pth --config configs/pc_eval_fp_mirror_rooms10.yaml --run-name PC_probe_<组>_rooms10`（注意：**下游 config 已是 rooms10 单语料，预训练 ckpt 内嵌架构自动恢复**）。判读预注册：本域 probe 的 {pc, none, onehot} 排序回答"id 在本域是否够用 + pc 本域是否有增量"；同时 PC_pc_rooms10/PC_none_rooms10 的 ft 版可作为 ④ 的"本域上界"参照（若本域 ft ≈ 2.9m 则 ④ 的 2.87m 只是数据量天花板而非迁移退化）。
- **D63 本域参照 + 分组分析：④ 改判"无迁移损失"（2026-11-29，人工执行）**：
  **本域参照（rooms10 原生预训练 100ep + probe，4320/480）**：pc 2.83m（%<1m 12.3%）/ none 2.91（10.0%）/ onehot 2.75（19.4%）——**④ 的 2.87/2.88m ≈ 本域 2.75–2.91m：跨家族 probe 无迁移损失**（2.8–2.9m 就是"4320 样本 + 冻结表征"协议的天花板，D61 的归因缺口关闭）。本域 onehot 仍最强（%<1m 19.4% 但 median 3.19 重尾）——id 捷径在本域依旧成立，PG3 结论小数据端旁证。预训练健康（scene_std pc 0.70/onehot 0.79，val ev 0.985–0.992）。
  **分组分析（2500 场景，pc−none 每场景 probe 误差差，D59 数据零成本复用）**：整体 mean −0.232m、57% 场景 pc 更优——PG2 的 modest 增益是**全谱一致**的。①**与 LOS 无关**（corr=−0.006；全 NLOS 839 场景 −0.211m vs 高 LOS −0.244m）——"几何在 NLOS 才值钱"的直觉不成立：仿真 CSI 的位置信息不因 NLOS 缺失（多径仍携带几何），与 7.68MHz 小带宽下 CSI→位置可直接回归一致。②**与难度负相关**（corr( none误差, pc−none )=−0.478）：pc 在 none 已经好的简单场景增益更大（−0.244m@高LOS 亦是简单场景），**在难场景不救命**——条件化是"锦上添花"而非"雪中送炭"，这与 ft vs probe 的巨大落差（1.19 vs 3.86）共同指向：**难样本的瓶颈在表征-定位的适配容量，不在信息缺失**。
  **Phase PC 预注册矩阵终局**：PG1✓ PG2✓(modest、全谱、LOS 无关) PG3✗ PG4✗ ④无迁移损失平局。**决策菜单（待人工）**：(a) PG6 机制杠杆一轮（P2 路径统计辅助——唯一未动用的物理监督；干净 vs 传感几何；geo_dropout）；(b) 叙事收笔——"任务无关 SSL 基座红利 −33%（大语料）+ 环境条件化被消费（错配 +11%）但无精度增量（两轴）"的诚实负结果 + 与 Phase B 的镜像结构，本身就是条件化信息含量的边界刻画；(c) 转向数据假设——现语料 7.68MHz/同族配方可能系统性压缩了"几何独特信息"，宽带（wide 口径已同 solve 生成，csi_wide.npz 全量在库）零生成成本的子研究：同协议宽带 vs 窄带下游对比，直接检验"带宽是不是条件化价值的前置条件"。

- **D65 P2 富物理监督：小规模判别力验证三层结论（2026-11-29，agent 代跑分钟级，产物已清理）**：
  **实现**：P2rich 逐快照 11 维目标（8 频带功率，ideal_csi 现算 + n_paths/first_delay/gain，link_summary.csv 现成——零生成侧改动）；`pc_data.scene_p2rich` + `max_scenes` 子集闸门 + `p2.rich` config 键 + `P2Head(out_dim)`；验证 config `configs/pc_jepa_p2val_{pc,onehot,shuffled}.yaml`（120 场景 × 3 epochs）。
  **第一层（训练期判别）证伪**：3 epochs 后 rich-P2 损失 onehot **0.057 < shuffled 0.134 ≈ pc 0.130**——假设"onehot 背不下逐快照谱"被证伪。**结构性原因：联合注意力让任何 scene_mode 的槽位都能从 CSI 上下文路由逐快照信息**，"只池化场景槽位"不构成几何瓶颈——训练期物理辅助头在此架构里无法区分"几何内容"与"CSI 泄露"。
  **第二层（方差分解）语料可行**：rich 目标场景间方差占比 63.6%（频带功率）/95.0%（径数）/67.1%（首径）/72.3%（增益）——场景间多径统计真的不同，判别的语料前提成立（P1 无区分度不是语料问题，是"每场景常数目标 id 必可背"的结构问题）。
  **第三层（跨场景迁移探针，判别力的正确口径）正向**：新工具 `p2_transfer_probe.py`——冻结 PC_pc_sionna/PC_onehot_sionna，偶 id 1250 场景拟合 Linear（pc 特征=PointPatchTokenizer 均值池化+TX 坐标；onehot=id embedding）→ 11 维位置边际多径统计，奇 id 1250 测试：**pc+TX nMSE 0.931（解释场景间方差 6.9%，且 train-fit 0.896≈test 0.931 是真泛化非记忆）< TX-only 1.000 < onehot 1.048（对未见 id 结构性崩塌，train-fit 0.867 证明纯记忆）**。**首个"pc 携带 id 不可能的物理内容"的判别性证据**——幅度温和（线性头 + 无 rich 监督的表征），但方向干净。
  **决策兑现（D64 路线 a）**：全量重训 **pc + rich-P2**（20 epochs ~4h；P2 权重 0.5/ramp 1——预注册：rich 监督应放大表征中的几何→传播通路，重训后 ① 重跑 p2_transfer_probe（预期 >6.9%）② 重测 ④ rooms10 迁移 probe；onehot/none 对照组复用现有 ckpt（onehot 的 rich 迁移失效是结构性的，无需重训）。命令：`CUDA_VISIBLE_DEVICES=<卡N> ... pc_csi_pretrain.py --config configs/pc_jepa_base.yaml --epochs 20 --run-name PC_pcrich_sionna`（base.yaml 需先加 `p2: {weight: 0.5, rich: true}` 变体 config）。### 12.7 阶段小结、下游数据盘点与决策菜单终局（2026-11-29，D64）

**判门记分牌（下游任务统一为 WiFi 定位 XY 回归；欧氏误差）**：

| 门 | 检验问题 | 预训练数据 | 下游数据 | 结果 |
|:--|:--|:--|:--|:--|
| PG1 | SSL 预训练健康性 | sionna 2500 场景 | —（预训练诊断） | ✅ 四组健康（D58）；shuffled 预训未复现错配污染（同族语料） |
| PG2 | 同分布点云增益 | 同上 | sionna 留出 120K 快照 | ✅ probe 3.86<4.09m（−5.6%，57% 场景更优；ft 侧未跑） |
| PG3 | pc > onehot（成色核心门） | 同上 | 同上 | ❌ onehot ft 1.14 ≤ pc 1.19m（D60） |
| PG4 | 几何特异性（错配预训） | 同上 | 同上 | ❌ 平局 1.19=1.19（同族错配无冲突，D58/D60） |
| ④(代 PG5) | 跨生成家族迁移 | sionna | dataset_10rooms（4320/480） | 平局 2.87 vs 2.88m；本域参照 2.75–2.91m → 改判"无迁移损失"（D61/D63） |
| PG5 | 族内 leave-scenes-out | — | — | 降级未跑（2500 同族留 2 个 gap 结构性小） |
| PG6 | 机制消融（P2/干净几何/geo_dropout/dual） | — | — | 未执行（P1 已证无区分度；P2 实现未启用） |

**三个横跨性洞察**：① SSL 基座红利真实且大——ft(pc) 1.19m vs scratch 1.79m = 误差 −33%、%<1m +22pp（Phase A G1 的点云版复现）；② 条件化被消费但不增值——评估期错配 +11% 证明 pc tokens 被用，但 onehot 查表/错配预训/跨家族三个方向都拿不到超过"背场景答案"的精度；③ 增益与 NLOS 无关（corr=−0.006，"几何在遮挡时才值钱"不成立）、与难度负相关（corr=−0.478，锦上添花不雪中送炭——难样本瓶颈在适配容量非信息缺失）。

**下游数据盘点与 level6 状态**：下游用过 sionna（同分布）与 dataset_10rooms（跨家族 + 本域参照）；**level6 从未使用**——卡在三件事：① 指纹系↔map.pcd 外参（人工核实中，硬前置）；② CSI 适配（ESP32 64 子载波 → tokenizer 的 config 变体）；③ TX 语义映射（1 手机发 / 4 ESP32 收 → 多链路行表示）。外参就绪后，level6（真实 CSI + 真实 SLAM 点云 + 515 点定位标签）是"预训练→真实部署"叙事的最后拼图与最强的迁移检验。

**决策菜单终局（经 2026-11-29 人工评注修订）**：
- ~~(c) 宽带子研究~~ **出局**（人工决策：实际采不到宽带数据，宽带下才成立的结论无用；条件化必须在 7.68MHz 部署口径下成立才有意义）。
- **(a) 升级为"P2 富物理监督"（当前唯一未被证伪的假设，调研支持）**：把"点云→传播规律"从自发涌现改为**显式监督**。调研（2026-11-29）：NeRF²（MobiCom'23，几何→信号连续神经场，实测监督）、Mi et al. 2024（**点云 + 深度学习直接预测 mmWave 逐径参数**——与 P2 同思路的最接近工作）、RadioUNet 族与数字孪生 RT 监督（几何→pathloss/信道统计）、WWM（RT 语料隐式监督）。我们的生成库径级真值（26 径系数/时延）在 solve 时已算出，只需导出进 sidecar（生成侧小改 + 239 重跑；或先内存态小规模验证判别力）。P1 已证无区分度（pc/onehot/shuffled 同降至 0.331，D58）——**富目标（逐径时延谱/径数/LOS 概率）才是判别性的**：onehot 没有几何，背不下逐径谱。
- **(b) 叙事收笔**（不变）：SSL 红利 −33% + 条件化被消费但两轴无增量 + "锦上添花不雪中送炭"的边界刻画，与 Phase B 镜像——条件化信息含量的诚实负结果本身可发。
- **新增路径：level6 接入**（等外参）——(a)/(b) 之后的共同下游，把结论推向真实世界。
- **建议顺序**：P2 富监督先小规模验证判别力（onehot 应背不下逐径谱）→ 239 重导出 sidecar + 全量重训 {pc,none,onehot} → ④/level6 重测迁移；若 P2 仍无区分度 → (b) 收笔。
- **D66 pc+richP2 全量重训：两个判读轴均无变化 → 路线 (a) 弹药耗尽，建议 (b) 收笔（2026-11-30，人工执行重训 + agent 判读）**：
  重训健康且 rich 监督确实塑造了场景 tokens——P2 rich 损失降至 **0.038**（头能从场景 tokens 解码逐快照多径）、**scene_std 0.38（基线 pc 0.127 的 3 倍）**、主 SSL 不受损（val ev 0.9965、ztgt_std 1.10）。
  **判读一（跨场景迁移探针，`--ckpt PC_pcrich_sionna/last.pth`）**：pc+TX nMSE **0.935 / 解释方差 6.5%** vs 基线 ckpt 0.931 / 6.9%——**无变化**。解释：P2 训练损失下降走的是 D65 第一层的结构混淆通路（联合注意力从 CSI 上下文路由逐快照信息），并非把"几何→多径"写进场景表征的可迁移部分——scene_std 的 3 倍是 P2 头逼出的方差，不是新几何内容。
  **判读二（④ rooms10 迁移重测，fp_probe 20 epochs）**：mean 2.82 / median 2.70 / %<1m 10.4% vs 基线 2.87 / 2.85 / 9.2%——噪声级（−0.05m）。
  **终局**：路线 (a) 的物理监督杠杆（P2 富目标）已动用且无效——两个判读轴 + 之前的训练期判别全部阴性。按 D64 预注册树 → **(b) 叙事收笔**。收笔叙事素材完整且互洽：① 任务无关 SSL 基座红利 −33%（大语料，G1 点云版）；② 环境条件化被消费（错配 +11%）但同分布无净增量（onehot≥pc）、跨家族/跨场景无迁移增益（④平局/无损失）；③ 机理链完整：P1 无区分度（常数目标可背）→ rich 目标可学但走 CSI 泄露通路（D65 一层）→ 泄露不产生可迁移几何（D66 判读一）→ 条件化 = 软性场景指纹而非可推理物理（D63 与 NLOS/难度无关）。可选补充实验（不阻塞收笔）：同分布 20-epoch probe（~1.7h，量 rich ckpt 的主任务影响，agent 不代跑）。**level6 接入仍等外参**；若未来外参就绪或宽带数据可得，本机理链直接给出预测：条件化增益需要"几何信息含量 > CSI 自含场景信息"的语料/任务才会显现。
  **补充（2026-12-01，人工补跑可选实验）**：同分布 probe 20 epochs（完整跑完）——rich ckpt 3.81m / %<1m 3.8% vs 基线 pc 3.86m / 3.4%：−0.04m 噪声级。**第三轴（同分布主任务）亦无变化**，D66 收笔结论三轴闭合：rich 监督既不产生可迁移几何（判读一）、不改变跨家族定位（判读二）、也不改变同分布主任务（本条）。
- **D67 新数据集接入启动：Intel5300 room638 真实 HAR（2026-12-01，探索 + 点云清理完成）**：
  **数据集**（`3D_dataset/Intel5300_CSI_dat2csv/`，Intel 5300 + csitool 真实采集，与 XRF55 同源硬件）：107 次运行（B 单人 ×52 / C 双人 ×55）→ 1143 个 CSV（每 CSV = 3 秒动作样本，~1600 包 @432Hz，Tx1→Rx1/2/3×30 子载波 re/im = 183 列，√SNR 缩放、相位未校正）。动作体系：B 13 类（7 日常+6 暴力）/ C 11 类（6 日常+5 暴力）；**人工决策：不含 cir 无关——本数据集无 cir；排除暴力任务 → 13 类 HAR 共 648 样本（B 334 + C 314）**；134 个未转换 dat 为损坏数据忽略（人工决策）；**35 个异常短文件（<100 包或 <1s）过滤**（人工决策，HAR dataset 类实现时生效）；2 个时间戳回绕文件（+2³²µs 可修复）。
  **点云 Map_room638**：25,773 点，主房间 x[-4.5,6.9]×y[-1.1,6.1]（L 形：主矩形+右侧延伸舱 x≈6.75 墙），门外泄漏已量化（左墙 x≈-1.35 门洞 y∈[0.75,2.05] 的门外走廊团簇 + x -10/-12 远离群）。**人工决策**：点云可修改——封门 + 剔团簇。实现 `build_room638_map.py`：①封门（门洞合成墙点 624 个，z 模板取相邻左墙段真实分布、密度匹配相邻墙 310 点/m，恢复 CSI 采集时"门关"状态）②剔外（3D 体素 0.3m 连通域最大组件 + 地图范围裁剪 x≤7.0）。产物 `data/room638_map/{map_cleaned.pcd(25,183 点), preview_clean.png(目检✓无门外残余), clean_report.json}`；原始 map.pcd 零改动。目检注意：右上斜墙为延伸舱顶墙（扫描漂移致微斜）保留；小型孤点残余 ≤0.2% 无害。
  **关键缺口（接入 HAR 前待办）**：TX/RX 位置无记录（人工将补，用于机理解释；HAR 条件化输入本身不阻塞）；点云扫描晚 CSI 4 个月（人工确认无实质改变）；HAR dataset 类（新任务类型=分类，复用 pc_data 模式：CSI (90,T)→tokenizer config + 13 类标签 + 短文件过滤）未实现——等指令。
### 12.8 room638 真实 HAR 下游（D68–D69b，2026-12-01）

数据集探索（Intel5300_CSI_dat2csv）：Intel 5300 + csitool 真实采集（与 XRF55 同源硬件），room638 教室，2026-07-23/24 采集；B 单人 13 类 ×52 次 + C 双人 11 类 ×55 次 → 1143 CSV（每 CSV = 3 秒动作样本 ~1600 包 @432Hz，Tx1→Rx1/2/3×30 子载波 re/im，√SNR 缩放）；Map_room638 点云 25,773 点（主房间 x[-4.5,6.9]×y[-1.1,6.1]，门外泄漏团簇已定位并清理）。人工口径决定：CSV 为准（损坏 dat 忽略）、35 短文件过滤、点云可修改（封门+剔外已做）、暴力不排除、任务 = HAR 分类、TX/RX 位置人工补（CloudCompare 目测）。

- **D68 room638 HAR 接入实现完成（2026-12-01，agent 实现 + 冒烟通过）**：TX/RX 位置收到（TX 柜台 (5.66,-0.57,0.84) / RX 台式机 PCIe 位 (2.3,3.6,0.32)，与点云自洽）。
  **新文件**：`build_room638_cache.py`（1143 CSV → `data/room638_cache/`：csi_amp (1108,90,1600) f32 幅度 + task13 630/暴力 478 + 35 短文件过滤 + 时间回绕修复 + TX/RX 位置入 meta——实际每类 43–53 均衡）；`csi_jepa/room638_data.py`（Room638HAR + 按类分层 85/15 train/test 535/95 + room638 单场景点云 map_cleaned.pcd 接入）；`har_room638_downstream.py`（har_probe/har_finetune/har_scratch 三方法 + CE + overall/每类 acc + 混淆矩阵 + label-fraction 就绪）；`configs/har_room638.yaml`（HAR CSI 几何：90 通道/1600 时步/patch (30,100) → CSI tokens = 3×16 = 48，每 token = 一条 RX × ~0.22s）。
  **架构参数化**：`PCSIJEPA` 增 csi_patch_c/csi_patch_t（缺省保持 sionna (1,8) 不变——旧 config/ckpt 零影响）。**部分迁移口径**：sionna ckpt → room638 HAR 时 transformer blocks/norm/场景支路（PointPatchTokenizer 直接适配清理版点云）**权重迁移 324 tensors**，CSI tokenizer 因几何不同（(2,256)→(90,1600)）**15 键随机重初始化**（形状过滤加载，如实打印）。channel_std 用 train-split 统计量。
  **冒烟（GPU，2 epochs × 3 方法）全通**：scratch/probe（部分迁移 324+15）/finetune 全链路 + results.json（overall/每类 acc/混淆矩阵）。修复 4 小 bug：文件名正则漏时间字段、np.load mmap 句柄式误用、csi_jepa 子目录相对路径少一级、load_map_points 4 列未切 xyz。
  **正式命令（三方法，~30-60 min 总量；单卡顺序即可）**：
```bash
cd ~/dev/X-Fi/XRF55_HAR
P=./pc_checkpoints/PC_pc_sionna/last.pth
PN=./pc_checkpoints/PC_none_sionna/last.pth
PO=./pc_checkpoints/PC_onehot_sionna/last.pth
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py     --method har_probe --pretrained $P --run-name HAR_probe_pc
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py     --method har_probe --pretrained $PN --run-name HAR_probe_none
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py     --method har_probe --pretrained $PO --run-name HAR_probe_onehot
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py     --method har_finetune --pretrained $P --run-name HAR_ft_pc
CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py     --method har_scratch --run-name HAR_scratch
```
  **判读预注册**：这是真实环境（真实 CSI + 真实点云 + 新任务类型分类）上的首轮检验——① har_probe_pc > har_probe_none：点云条件化在真实环境的零样本价值；② har_ft_pc > har_scratch：SSL 基座红利是否延伸到真实域（部分迁移口径）；③ onehot 在单场景数据集上 = "单场景 id"，与 pc 对比意义有限（如实呈现）。注意：随机分层划分下同 session 相邻样本高度相似，绝对数字偏乐观——先跑通管线，跑完再议划分口径（按 run/session 划分更严）与 epochs。
- **D69 room638 真实 HAR 首轮结果（2026-12-01，人工执行 §12.8 五条，test=95 分层 held-out）**：
  | 条目 | overall acc | 备注 |
  |:--|:--|:--|
  | HAR_probe（pc 冻结） | **0.432** | 每类最好组之一（approach 1.0 / standstill 0.86） |
  | HAR_probe（none 冻结） | 0.305 | wave/bend/jump 三类完全为 0 |
  | HAR_probe（onehot 冻结） | 0.389 | — |
  | HAR_ft（pc 全解冻） | 0.537 | jump 0.0 / bend 0.17 / highfive 0.25 |
  | HAR_scratch（同配方） | **0.589** | standup 1.0 / approach 1.0 |
  **判读**：① **零样本条件化价值首次在真实环境复现**——probe pc 0.432 > none 0.305（+12.7pp，相对 +42%），且 none 组 wave/bend/jump 三个动态类完全为 0 而 pc 组全部非零：真实环境上"点云知道房间几何"给了动态动作最基本的判别可能——这是整个条件化研究里**幅度最大的一次 pc vs none 差距**（sionna 同分布仅 −5.6%）。onehot 0.389 介于两者之间（单 id 也能承载部分"这是 room638"的信息）。② **SSL 基座红利未延伸到真实域**——scratch 0.589 > ft(pc) 0.537（−5.2pp，≈2 个样本的噪声级差距，但方向为负）：20-epoch 部分迁移（CSI tokenizer 重初始化）+ 恒定 lr 下，随机初始化的同族 Intel 5300 编码器反而在小数据上更灵活。**与 Phase A 关键差异**：Phase A 的 CSI 与预训练语料同构同分布（XRF55 上预训+微调），这里预训练域（sionna 仿真 (2,256)）与目标域（真实 (90,1600)）几何完全不同——部分迁移的"域差距"吃掉了红利。
  **注意事项（判读边界）**：① 随机分层划分下同 session 相邻样本高度相似，绝对数字偏乐观（±1 样本 = ±1pp）；② 95 样本 test 上 5.2pp ≈ 5 个样本，.ft vs scratch 差异在统计边缘；③ epochs=100 对 535 样本的 ft/scratch 可能过拟合成 scratched-100 vs pretrained-20 的隐式不对称——**严判前需补**：按 run/session 划分（更严）、scratch/ft 缩短 epochs 对齐步数、以及（可选）room638 自身 SSL 预训练。
  **下一步候选（待人工决策）**：(i) 划分与步数对齐的严格重测；(ii) room638 CSI 自 SSL 预训练（~1h CSI 量，任务无关）后再 probe/ft——检验"真实域自监督"能否恢复红利；(iii) sionna+room638 两级预训；(iv) 收笔（真实环境零样本条件化价值 +12.7pp 已是可写的正结果）。
- **D69b 补充 HAR_ft_none（2026-12-02，人工补充执行）**：ft 口径 pc 0.537 vs none 0.495（+4.2pp，≈4 个样本）——**ft 口径下点云条件化同样占优**（与 probe 口径 +12.7pp 同向），且 none 组 bend/jump 仍为零分（pc 组 jump 0.0/bend 0.17 也弱——动态动作整体是全表短板）。六条汇总（acc）：
  | | probe | ft | 
  |:--|:--|:--|
  | **pc** | **0.432** | **0.537** |
  | none | 0.305 | 0.495 |
  | onehot | 0.389 | — |
  | scratch | — | 0.589 |
  修正后的完整排序判读：① 零样本条件化价值 +12.7pp 且 ft 口径 +4.2pp **双口径同向**——条件化在真实环境的正价值比单一口径更可信；② scratch 0.589 仍是全场最高——SSL 跨域红利未恢复的结论不变（域差距 + 小数据下"同族 Intel 5300 编码器从零更灵活"）；③ 动态动作（jump/bend/wave）是全表共性短板（所有配置都接近零分或最低档）——CSI 对快速大幅动作的判别在小带宽/该房间布局下先天受限，或标注段内动作幅度的采集一致性问题，值得人工看几段波形确认。
- **D70 严判口径落地：自 SSL 预训练 + B/C 任务域拆分（2026-12-01，人工批准"按建议顺序，划分只分 B/C=区分单人和双人"）**：
  **实现**：① `room638_csi_pretrain.py` + `configs/room638_pretrain.yaml`——room638 自 SSL 预训练（任务无关 JEPA，语料 = 全部 1108 样本含暴力与下游 test CSI【协议披露】；pc 场景支路 = map_cleaned.pcd 单场景，与下游 HAR 一致；CSI 网格 (3,16)，掩码/EMA/日程同 sionna 配方；1108@b64 = 18 步/epoch，100 epochs ≈ 30 min）；② `har_room638_downstream.py` 增 `--session B|C`：单任务域拆分（B=单人 7 类 / C=双人 6 类——类空间不重叠，独立任务），域内标签重映射、分层 85/15（B 284/50，C 267/47）。冒烟全通（自预训 1 epoch + B/C 两域下游）。
  **实验矩阵（正式）**：
  ```bash
  cd ~/dev/X-Fi/XRF55_HAR
  # ---- 第 1 步：自 SSL 预训练（~30 min）
  CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python room638_csi_pretrain.py       --config configs/room638_pretrain.yaml --run-name PC638_self
  # ---- 第 2 步：两任务域 × 三基座 × {probe, ft}（判据见下；每条分钟级）
  # 基座：①自预训 ②sionna-pc（跨家族）③none（无条件）④scratch（从零）
  PR=./pc_checkpoints/PC638_self/last.pth
  PS=./pc_checkpoints/PC_pc_sionna/last.pth
  PN=./pc_checkpoints/PC_none_sionna/last.pth
  PO=./pc_checkpoints/PC_onehot_sionna/last.pth
  for SESS in B C; do
    CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py \
        --method har_probe --pretrained $PR --session $SESS --run-name HAR638_probe_self$SESS
    CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py \
        --method har_finetune --pretrained $PR --session $SESS --run-name HAR638_ft_self$SESS
    CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py \
        --method har_probe --pretrained $PS --session $SESS --run-name HAR638_probe_sionna_pc$SESS
    CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py \
        --method har_finetune --pretrained $PS --session $SESS --run-name HAR638_ft_sionna_pc$SESS
    CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py \
        --method har_probe --pretrained $PN --session $SESS --run-name HAR638_probe_none$SESS
    CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py \
        --method har_finetune --pretrained $PN --session $SESS --run-name HAR638_ft_none$SESS
    CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py \
        --method har_probe --pretrained $PO --session $SESS --run-name HAR638_probe_onehot$SESS
    CUDA_VISIBLE_DEVICES=<卡N> conda run -n xfi --no-capture-output python har_room638_downstream.py \
        --method har_scratch --session $SESS --run-name HAR638_scratch$SESS
  done
  ```
  **判读预注册**：① 自预训红利（域内公平口径）：self-ft > scratch（单人/双人两域同向）→ "真实域自监督有效"；② 条件化价值：self-probe(pc) ≥ self-probe(none) 且 self-ft(pc) ≥ none/scratch——点云条件化在域内/跨家族的真实 HAR 上的净贡献；③ sionna 跨家族：sionna-pc vs self 基座（域差距量化）。onehot 在单场景上仍是"单 id"弱对照。**注意**：同 session 内随机划分的乐观偏差仍在（B/C 各自内部同动作相邻 run 相似），但 B/C 分域后"训练域 vs 测试域"至少分离了单/双人两种情境。
- **D70supp 逐径引导的"意图对齐"修复：P2 挂块前 patch_net 输出（2026-12-02，agent 实现 + 冒烟通过）**：人工澄清意图——逐径真值引导**仅限预训练阶段**（sionna 有真值），下游真实数据**不允许要求物理真值**；且该引导的目的是让模型内化"几何→传播"以惠及免物理标签的下游。**实现**：`p2.pre_block` config 键——P2 头改挂**块前 patch_net 输出**（结构上不接触 CSI，泄露混淆按构造消除；成本零——同一 forward 内的已有张量），旧 post_block 行为保留（config 可回退）。冒烟通过（p2 0.473 有限）。**内建诊断**：post_block 版重训曾把 rich-P2 损失压到 0.038（D66）——pre_block 版若显著更高（预期），即为泄露混淆的直接量化证据。**待执行**：pre_block 全量重训（~4h）→ room638 HAR probe/ft 重测（与 pc 基线 0.432/0.537 对比）→ ④ rooms10 迁移探针复测。此为"预训练逐径引导"假设的**干净检验**（D66 的阴性结果带泄露混淆，不作数）。
- **D72 任务口径修正（2026-12-02，人工澄清）**：room638 的 HAR 任务**从未排除暴力数据**——正确口径 = 暴力动作保留、重复变体合并为一类（kicksim1–3→kicksim、punchsim1–3→punchsim、kickleft/right→kick、punchleft/right→punch；kicksim 与 kick 情境不同不互并）→ **18 类、全部 1108 样本入任务**（B 域 9 类 / C 域 9 类变体同步支持）。**D67–D71 的全部 room638 实验均为误口径（暴力整体排除的 13 类）**，其数字不可与修正口径混用（保留为 deprecated mixed13 口径复现用）。实现：`Room638HAR(task='merged18'|'B'|'C'|'mixed13')` + `ACTION_MERGE` 合并表；下游 `--task` 旗标（缺省 merged18）。修正口径冒烟通过（1108 样本、18 类）。**D69/D71 的定性结论在修正口径下需重验**（probe/ft 排序可能变化；暴力类动作幅度大、可能反而好分——kicksim/punchsim 类样本多至 130+）。正式矩阵（D70 八条 + mixed13 复现两条可选）需在 merged18 口径下重跑。
  **参数化落地（同日）**：`Room638HAR(domain='all'|'B'|'C', violence='include'|'exclude')` 两个正交参数替代单旗标——四种组合实测：18 类/1108 样本（all+include，修正后标准）、13 类/630（all+exclude）、9 类/573（B+include）、7 类/324（B+exclude）、9 类/535（C+include）、6 类/306（C+exclude）。下游 CLI 同步 `--domain/--violence`；**run 命名约定：18 类结果用 `HAR18_*` 前缀、13 类复现用 `HAR13_*`——与 D69 旧名（HAR_probe_pc 等）隔离，已有结果零覆盖**。
- **D73 修正口径（18 类）首轮完整矩阵（2026-12-02，人工执行八条；test=167 分层 held-out）**：
  | 基座 | probe | ft |
  |:--|:--|:--|
  | **self（room638 自SSL）** | **0.389** | **0.449** |
  | sionna_pc | 0.335 | 0.407 |
  | none | 0.251 | 0.359 |
  | onehot | 0.293 | — |
  | scratch | — | 0.413 |
  **判读（18 类口径）**：
  ① **条件化三口径全胜且幅度更大**：probe pc 0.389 vs none 0.251 = **+13.8pp**（13 类口径 +12.7pp → 18 类 +13.8pp）；ft +9.0pp——**合并进来的暴力类正是条件化增益的主要来源**（这些动作幅度大、CSI 特征强，几何上下文对其区分价值高）。
  ② **成色门首次通过**：pc 0.389 > onehot 0.293（**+9.6pp**）——13 类口径下 pc 仅 +9.6pp vs onehot 的相对关系待精确化（旧口径 probe pc 0.432 > onehot 0.389 = +4.3pp；新口径 +9.6pp）——合并暴力类后 pc 相对 onehot 的优势**翻倍**。onehot 能背"这是 room638"但背不下"房间里哪个位置在踢"——几何内容的判别价值在大动作类上显现。
  ③ **自预训红利正向**：self-ft 0.449 > scratch 0.413（+3.6pp；probe self 0.389 最高单列）——域内公平口径下 SSL 红利恢复（D69 的 scratch 反超确认为口径+域差距伪影）。
  ④ **跨家族差距**：self > sionna_pc：probe +5.4pp / ft +4.2pp——与 rooms10 迁移结论一致（跨域可用但不及本域）。
  **每类观察（ft_self）**：最好 standstill 1.0 / approach 1.0 / standup 0.86 / punchsim 0.78；最差 **bend 0.0 / jump 0.0 / highfive 0.0 / walk 0.14**——jump/bend 在 13 类与 18 类口径下持续垫底（疑似采集段动作一致性或幅度问题，建议人工看波形）。
  **总判（D69→D73 对比）**：条件化正价值（①②）与自预训红利（③）在修正口径下**全部确认且幅度放大**——18 类口径（含合并暴力）是条件化研究的主战场，后续实验（P2 泄露修复重训、④/level6 迁移）均应以 18 类为准。
- **D71 严判矩阵结果与终局判读（2026-12-02，人工执行 D70 矩阵 16 条 + 自预训 100ep；B 域 test=48，C 域 test=47）**：
  **自预训健康**（PC638_self 100ep：loss 0.226→0.074、ztgt_std 0.96、scene_std 0.24、val ev 0.986——loss 单调下降、无塌缩）。
  **完整矩阵（overall acc）**：
  | 基座 | B 域 probe | B 域 ft | C 域 probe | C 域 ft |
  |:--|:--|:--|:--|:--|
  | **self（room638 自SSL）** | **0.438** | **0.500** | **0.617** | **0.681** |
  | sionna_pc（跨家族） | 0.375 | 0.396 | 0.553 | 0.638 |
  | none（无条件） | 0.354 | 0.375 | 0.426 | 0.596 |
  | onehot | 0.417 | — | 0.532 | — |
  | scratch | — | 0.500 | — | 0.617 |
  **判读（预注册兑现）**：
  ① **自预训红利成立（域内公平口径）**：self-ft B 0.500 / C 0.681 ≥ scratch B 0.500 / C 0.617——B 打平、C +6.4pp；self-probe B 0.438 / C 0.617 双域为全 probe 最高。"真实域自监督有效"在严判口径下成立（回答 D69 的 scratch 反超：那是随机划分+跨域部分迁移的混合伪影）。
  ② **条件化价值**：域内 self-probe(pc) 0.438/0.617 > self-probe(none)？none-self 基座未跑（矩阵为 none-sionna——**口径缺口**：条件化对比需要 self-pc vs self-none，后者未训）——先按 sionna 基座内比：probe pc 0.375/0.553 > none 0.354/0.426（B +2.1pp / C +12.7pp），ft pc 0.396/0.638 > none 0.375/0.596（B +2.1pp / C +4.2pp）——**两域四口径全部 pc>none，C 域 +4.2~12.7pp**。条件化正价值在严判口径下保持。
  ③ **跨家族量化（D59 的严判版）**：域内 self ft 0.500/0.681 vs sionna_pc ft 0.396/0.638——**B 域 self 领先 +10.4pp**（跨家族基座在单人域明显退化），C 域 +4.3pp。sionna 预训可跨家族迁移但不达本域自训水平——正是"域差距可量化"的干净结论。
  ④ onehot probe B 0.417 > pc probe 0.375（B 域 id 查表仍强）；C 域 pc probe 0.553 > onehot 0.532（微弱反超）。混合信号：冻结口径 id 与 pc 互有胜负，ft 口径见 §12.8 首轮（onehot 未跑 ft）。
  **局限（如实）**：B/C 各自内部随机划分的同 run 相似性仍在（但 B/C 分域已消除单/双人情境混杂）；95→47 样本的 test 粒度 ±2pp。**总收笔判据**：Phase PC 最终叙事 = "任务无关 CSI-JEPA 基座（本域自SSL）在真实 HAR 上 probe 0.617/ft 0.681（双人域），自预训红利与条件化正价值（C 域 probe +12.7pp 等）双确认，跨家族迁移可量化（B 域 −10.4pp）"——负结果（同分布 onehot≥pc）与正结果并存，边界刻画完整。
- **D70 HAR_ft_none 补跑：2×2 矩阵齐整，条件化增益在两种口径下均为正（2026-12-02，人工执行）**：
  | | probe（冻结） | finetune（全解冻） |
  |:--|:--|:--|
  | **pc（点云条件化）** | 0.432 | 0.537 |
  | **none（无场景支路）** | 0.305 | 0.495 |
  **条件化增益**：probe 口径 **+12.6pp**、ft 口径 **+4.2pp**——**两种口径下均为正**。微调（encoder 可自由适配 room638）能回收大部分差距（none 0.305→0.495），但点云条件化仍保留 +4.2pp 净增益；冻结口径下差距最大（none 组 wave/bend/jump/pointleft 四类全零，pc 组无全零类）。**预训练增益**：ft(pc) − scratch = −5.3pp（域差距，维持 D69 判读）。
  **完整叙事定稿（Phase PC 真实环境章节）**：① 零样本条件化价值真实且大（冻结 +12.6pp，none 组动态类全零→pc 全非零）；② 微调可部分替代条件化（+4.2pp 残余增益），但"场景支路 + 其预训权重"仍净有益；③ 仿真预训练的 CSI-tokenizer 红利未跨域（scratch ≥ ft），跨域应配 room638 自 SSL（候选 ii）；④ 严格口径（按 run/session 划分）待做，绝对数字偏乐观。**与 Phase B 的对照**：floorplan 条件化在 DLoc 上同分布零增量；点云条件化在真实 HAR 上零样本 +12.6pp/微调 +4.2pp——条件化价值出现在"模型 otherwise 不知道环境"的口径（冻结/跨域），与 Phase B-v2 的机理教训自洽。

## 13. Phase HAR-SYN：sionna_har 合成语料上的预训练 × 条件化 2×2 验证（2026-12-05，方案已批准并实施）

### 13.1 背景与数据集接入（D74）

**动机**：room638 章节（§12.8）收笔后——rich 物理监督路线弹尽（D66 三轴闭合），人工决策专注基本 pc 条件化；"公开的、有环境点云的感知数据集"经调研不存在（MM-Fi LiDAR 人体裁剪、ViWi/Raymobtime 无室内 LiDAR、DeepSense 人工排除）；因此人工在生成机用 sionna 生成人体感知语料 **sionna_har_dataset**（1800 序列，管线见 SIONNA_PIPELINE.md Phase HAR——本仓库对其与 sionna_gen/ 均只读消费，硬约束）。

**数据集实测事实（agent 逐条扫描 + 抽验）**：
- 1800 序列三个区：**seq<840 单人 HAR 区 = 10 类 × 84 完全均衡**（实测零违例）/ 840–1379 多人区（2/3/4 人 × 180）/ 1380+ PI 补充区（21 身份 × 20）。逐序列 `csi.npz`（csi (T,2,1,128) complex128 + csi_nohuman (2,128) 空室基线）+ `meta.json`（room/tx/rx/persons/rf）。磁盘 1.8G，QC 全 PASS。
- **任务区只用 HAR 区**（本轮只做 HAR 任务，PC/PI 人工决策不做）。房间复用 2500 库 scene.xml，HAR 区涉及 **251 间**；env_pc 已批量导出 `data/har_env_pc/scene_<id>.npz`（export_har_env_pc.py 复用量产 pointcloud_exporter：面积加权 40960 → FPS 2048、不含房顶、seed 3407 与定位语料同约定；92M）。
- **v1 已知局限（判读时必须记住，agent 实证）**：① 多人区 CSI = 空室基线逐位复刻（har_build.py "v1 多人暂用基线"——PC 任务 v1 不可解）；② 人体扰动对两个 RX 相同（按 rx0 链路几何算一次）；③ 幅度标定失衡：人体解析项比空室基线大 1–2 个数量级（抽 43 单人序列 30% 比值 >30×，极端 645×），LOS 阻挡项为频域平坦常数 → **能量跳变捷径存在**，controls 比以往更重要；④ walk 系 146 序列 267 帧（clip 窗口 2.667s），其余 300 帧。

**新增文件（全部新文件，零改动现有文件）**：
- `export_har_env_pc.py` — HAR 区房间 env_pc 批量导出（import sionna_gen.pointcloud_exporter，只复用零修改）
- `csi_jepa/sionna_har_data.py` — SionnaHarCorpus/Dataset/collate（HAR 区装载、分层划分、env 装载）
- `har_sionna_har_downstream.py` — probe/ft/scratch × scene-mode {pc,none,onehot,shuffled}
- `configs/har_sionna_har.yaml`

**设计决定（D74）**：
- **CSI 表示**：幅度 |CSI| → (256,300) f32，通道 rx-major（RX0 128 SC + RX1 128 SC）；267 帧序列以自身逐通道均值填充到 300（避免 channel_std 归一后填充区呈非常数偏置）；数据层零归一化（陷阱 9），channel_std 统计量 = train split。har_csi patch (32,100) → grid (8,3)=24 CSI tokens（32 SC/行恰对齐 RX 边界）+ 64 pc tokens = 88。选幅度不选 re/im：与 room638 HAR 协议同构、可横向比较（re/im 变体留后续）。
- **协议**：按类分层 85/15（seed 3407+17，多方法共用）、mirror 口径无 val、last-model headline、CE、results.json 含每类 acc + 混淆矩阵。
- **预训源**：`PC_pc_sionna/last.pth`（2500 场景定位语料 pc 基座，20ep）。**partial transfer 实测 324 tensors 迁移 / 15 skipped**（CSI tokenizer 因 (2,256)→(256,300) 几何不同重初始化；场景支路 patch_net + transformer blocks 整体迁移——与 room638 迁移清单逐位同款）。none 构型 329/10（无场景支路，patch_net 键 unexpected 丢弃）。
- **shuffled 语义**（fp 脚本同款）：模型本体按 pc 构建，仅 eval 期批内 randperm 场景错配——探针是否真读点云内容的反捷径检验。

### 13.2 实验矩阵：预训轴 × 条件化轴（7 runs）

| run name | 方法 | 预训 ckpt | 条件化 |
|:--|:--|:--|:--|
| HARSYN_scratch_none | scratch | — | none |
| HARSYN_scratch_pc | scratch | — | pc |
| HARSYN_probe_none | probe | PC_pc_sionna | none |
| **HARSYN_probe_pc** | probe | PC_pc_sionna | **pc** |
| HARSYN_probe_shuffled | probe | PC_pc_sionna | shuffled（eval 错配） |
| HARSYN_ft_none | finetune | PC_pc_sionna | none |
| **HARSYN_ft_pc** | finetune | PC_pc_sionna | **pc** |

**判断轴（预注册）**：
- ① **预训红利** = probe_pc − scratch_pc、ft_pc − scratch_pc（2500 场景定位语料预训在合成 HAR 上的迁移效果——本轮主问题）
- ② **条件化增益 = pc − none**，三挡各测一次：scratch 挡（无预训时条件化是否有效）/ probe 挡（预训后的零样本条件化价值）/ ft 挡（微调后残余增益——room638 D70 的 +12.6pp/+4.2pp 结构是否复现）
- ③ **反捷径** = shuffled ≪ pc ⇒ pc 支路真在读几何内容；shuffled ≈ pc ⇒ 条件化增益可疑（能量捷径或场景先验）

**冒烟记录（agent，产物已清理）**：none 挡 probe/scratch/ft 三路径 + pc 挡 probe + shuffled 挡 probe，全链路（迁移清单/channel_std/训练/评估/results.json）正常；710/130 划分（每类 13 test）；单 run 约 12 步/epoch，V100 实测 ~1s/it，100 epochs 约 25–40 min/run。

### 13.3 命令手册（训练由人工执行；先 nvidia-smi 挑卡；XRF55_HAR/ 下执行）

```bash
# env_pc 已由 agent 导出完毕（data/har_env_pc/ 251 间，2026-12-05）；如需重建：
# conda run -n xfi python export_har_env_pc.py

PS=pc_checkpoints/PC_pc_sionna/last.pth
# 预训轴下界（scratch 2 挡）
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python har_sionna_har_downstream.py --method har_scratch --scene-mode none --run-name HARSYN_scratch_none
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python har_sionna_har_downstream.py --method har_scratch --scene-mode pc   --run-name HARSYN_scratch_pc
# 预训轴主线（probe/ft × pc）
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python har_sionna_har_downstream.py --method har_probe    --pretrained $PS --scene-mode pc --run-name HARSYN_probe_pc
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python har_sionna_har_downstream.py --method har_finetune --pretrained $PS --scene-mode pc --run-name HARSYN_ft_pc
# 条件化轴对照（none）+ 反捷径（shuffled）
CUDA_VISIBLE_DEVICES=1 conda run -n xfi --no-capture-output python har_sionna_har_downstream.py --method har_probe    --pretrained $PS --scene-mode none --run-name HARSYN_probe_none
CUDA_VISIBLE_DEVICES=1 conda run -n xfi --no-capture-output python har_sionna_har_downstream.py --method har_finetune --pretrained $PS --scene-mode none --run-name HARSYN_ft_none
CUDA_VISIBLE_DEVICES=1 conda run -n xfi --no-capture-output python har_sionna_har_downstream.py --method har_probe    --pretrained $PS --scene-mode shuffled --run-name HARSYN_probe_shuffled
```
（7 条两两独立，可按上示分两卡并行；单 run 约 0.5h。）

### 13.4 结果与判读（2026-12-05，人工执行 7 条；test=130，每类 13；单 seed）

| run | overall acc | transfer |
|:--|:--|:--|
| scratch_none | **0.646** | — |
| scratch_pc | 0.546 | — |
| probe_none | 0.315 | 329/10 |
| probe_pc | 0.292 | 324/15 |
| probe_shuffled | 0.300 | 324/15 |
| ft_none | 0.569 | 329/10 |
| ft_pc | 0.623 | 324/15 |
| ft_shuffled | 0.362 | 324/15 |

**三轴判读（预注册兑现）**：
① **预训红利**：probe 口径大负（pc 挡 −25.4pp / none 挡 −33.1pp——冻结跨域特征 + 随机重初始化 CSI tokenizer 的退化，与 room638 probe 退化同模式且更重）；ft 口径混合（**pc 挡 +7.7pp 正红利**——room638 上 sionna_pc ft 首次为负、此处转正；none 挡 −7.7pp）。
② **条件化增益（pc − none）**：**仅 ft 挡为正（+5.4pp）**；probe 挡 −2.3pp、scratch 挡 **−10.0pp**（随机场景支路在 mean-pool 头下 = 池化噪声：64 个 pc tokens 占 73% 池化权重）。与 room638 结构相反（彼处 probe +12.6pp 最大、ft +4.2pp）——冻结层条件化价值在本语料不复现，条件化价值需微调适配后才显现。
③ **反捷径**：probe 层 shuffled 0.300 ≈ pc 0.292（+0.8pp 噪声级）→ 冻结层无点云内容读取（与 ② 一致）；**ft 层反捷径控制缺失（无 ft_shuffled）**→ ft 挡 +5.4pp 无法区分"几何内容"vs"房间身份先验/优化噪声"。
**每类观察**：probe 层 wave 0.08 三挡一致垫底；ft_pc 最好 type_keyboard/stand_up 0.85、最差 fall 0.38；scratch_pc bend_pickup 0.92。
**局限（如实）**：单 seed；test=130（1 样本=0.77pp，scratch_none 0.646 与 ft_pc 0.623 的 2.3pp=3 样本，噪声级边缘）；v1 语料人体解析项主导 + 频域平坦阻挡捷径存在（D74 §13.1）；scratch_pc < scratch_none 的 −10pp 为单 seed 观察。
**收笔候选叙事**：v1 合成 HAR 语料上，2500 场景预训的价值仅在"ft+pc"口径兑现（+7.7pp），冻结 probe 跨域退化加重（−25pp）；条件化增益仅 ft 挡 +5.4pp 且反捷径控制未闭合——**下一步缺口 = ft_shuffled（可选 ft_onehot）**，闭合后方能定语 ft 条件化的性质。

**补充（2026-12-05，人工补跑 ft_shuffled）**：**HARSYN_ft_shuffled = 0.362**（per-class：sit_down 0.15/stand_up 0.23/walk_slow 0.15 塌陷，type_keyboard 0.62 存活）——较 ft_pc **−26.2pp**、较 ft_none **−20.8pp**。三轴收口：
③ **反捷径闭合（ft 层）**：错配点云使 ft 从 0.623 塌到 0.362，且呈"**错配比没有更糟**"签名（0.362 < 0.569）——模型确实在读取点云的房间特异信息，且错误几何主动误导（房间→活动先验按设计近乎均匀，难以解释"有害先验"；"几何内容归一"解释自然涵盖此签名）。**③ 判定：ft 层条件化增益 +5.4pp 为真实内容读取**。
**终局叙事（Phase HAR-SYN v1）**：v1 合成 HAR 语料上，2500 场景定位预训的价值在 ft+pc 口径兑现（红利 +7.7pp，room638 上为负、此处转正）；冻结 probe 跨域退化加重（−25pp）；**点云条件化的正价值存在但只在微调后显现（+5.4pp，反捷径闭合确认）**，冻结层条件化不复现（池化噪声机理：64 pc tokens 占 mean-pool 73% 权重）。
**遗留口子（可选，不阻塞收笔）**：ft_onehot（房间 id 查表、无几何）可进一步区分"几何内容"vs"房间身份键控"；2×2 四角多 seed 压噪声（test=130，1 样本=0.77pp）。

### 13.5 Phase HAR-SYN v2：三任务扩展（D75，2026-12-05，方案已批准并实施）

**背景**：人工在生成机产出 v2 语料 `sionna_har_dataset_v2/`（README + SIONNA_PIPELINE §HAR2 为权威文档；本仓只读消费）。v2 修复 v1 全部三大缺陷（agent 实证）：① 人体几何世界系化——站位分层首次真实生效（strong 层扰动 |csi|/|基线| 2.1–2.9×，weak 层 ~1.0）；② 多人逐人扰动求和（v1 纯基线复刻——pplcnt 首次可学）；③ 散射定标修复（扰动典型 1–20%，环境基线主导能量预算；v1 人体项 100–600×）。三合一空室基线（漫散射主解/specular/LOS 差分）+ 增强解析模型（40 点 Fresnel 散射 + LOS 阻挡作用于真实直射径）。

**命名约定（人工指示）**：`pplcnt`=people counting、`pplid`=people identification；`pc` 专指点云条件化。

**数据实测（agent 扫描 + README）**：3096 生产（cycle 1512/sit 504/bend 252/fall 504/pplcnt 240/pi 84）→ **18,648 窗**（3s@100Hz，3s 窗 stride 0.5s；fall 事件对齐单窗、sit 相位拆分双标签）；csi.npz (T,**7**,128) c64（n_rx 全库恒 7）；窗口索引 18,648 行零重复。三任务口径：**har** 单人窗 16,968（10 类）；**pplcnt** 全窗（1/2/3/4 人 = 16968/560/560/560，91:3:3:3 不平衡）；**pplid** 单人窗（42 身份**各恰 404 窗**，生产级划分下 test 每身份恰 58 窗——天然完美均衡）。身份=缩放克隆（42 = 21 RL 体型 × 2 人体测量抽样）；增广 speed {0.8,1.0,1.25} + LOS 镜像 ~50/50。磁盘 14G；QC 仅地面坐 −0.09m 记录项 ×458。

**设计决定（D75）**：
- **一份生产级划分三任务共用**：全 3096 生产 85/15（seed 3407+17），分层键 = 单人生产 (标签组, 身份)（252 组合均匀，组由窗口标签集派生：fall 单窗/sit 双标签/其余单标签，pi 并入单人流）、pplcnt 生产按 n_persons → 实测划分 2640/456，test 每类覆盖（har 每类 84–371、pplcnt 84/类少数类、pplid 58/类）。落实 README §6 红线（窗口重叠 250/300 帧，按窗划分必泄漏）。
- **通道与 v1 逐位同款（人工批注）**：切窗 [t0:t0+300]（全库窗口恰 300 帧零填充），幅度 |·| rx0+rx1 → (256,300) rx-major；har_csi patch (32,100) → grid (8,3)+64 pc tokens = 88；partial transfer 预期 324/15。
- **pplcnt 不平衡处理**（人工问询后定案）：全窗 + **类频反权 CE**（权重均值 1，实测 0.043/1.319/1.319/1.319）+ results.json 三线报告（overall/macro/**恒猜"1 人"基线**）；少数类 test 精度天花板 84 窗/类（±1 样本=1.2pp，数据量上限，协议无关）挂账；`--pc-balanced` 生产级平衡子样（1 人窗 68/12 生产 → 2156 窗）留可选。
- **channel_std**：train 窗固定 2000 窗子样（seed 3407+31），磁盘缓存 `../data/sionna_har_v2_stats_<task>.npz` 跨 run 复用（冒烟已预建三任务缓存）。
- **reader**：LRU 生产缓存（64 生产/worker）；房间 env_pc 按 room 级（布局实例共享几何已实证）；400 间 env_pc 已导出（251 v1 覆盖 + 149 v2 新增，146M）。
- **epoch 预算**：数据 ×20，probe/ft 100→20（总步数 ~4× v1）；mirror 口径不变。

**新增文件**：`csi_jepa/sionna_har_v2_data.py`（SionnaHarV2Corpus/V2WindowDataset/collate）、`sionna_har_v2_downstream.py`（--task {har,pplcnt,pplid}）、`configs/sionna_har_v2.yaml`、export_har_env_pc.py `--v2` 旗标。**冒烟记录**：三任务 reader 断言 + probe/scratch/ft × none/pc/shuffled + pplcnt 平衡开关全链路通过；transfer 实测 none 挡 329/10、pc 挡 324/15（与 v1 逐位同款）；冒烟产物已清理。

### 13.6 v2 实验矩阵（3 任务 × 8 挡 = 24 条；判断轴预注册同 D74）

| 挡 | 回答 |
|:--|:--|
| ① 预训红利 = probe_pc−scratch_pc、ft_pc−scratch_pc | 2500 场景定位预训在 v2 三任务的迁移 |
| ② 条件化增益 = pc−none（scratch/probe/ft 三挡；pplcnt 以 macro 计） | 点云条件化价值（v1 仅 ft 挡 +5.4pp；v2 环境信号不再被人造人体项淹没——更干净检验） |
| ③ 反捷径 = shuffled ≪ pc | 点云内容读取（probe+ft 双层） |

任务判读点：pplcnt 少数类 84 窗/类精度上限；pplid sim-to-real 最弱（身份=缩放克隆）；v2 无接收机前端建模（人工决定暂不建模）。

**命令手册**（XRF55_HAR/ 下；先 nvidia-smi 挑卡；单卡串行本任务 8 条 ≈ 5.5h）：

```bash
PS=pc_checkpoints/PC_pc_sionna/last.pth
# 卡 0：HAR 8 条
for M in "har_probe pc" "har_probe none" "har_probe shuffled" "har_finetune pc" "har_finetune none" "har_finetune shuffled" "har_scratch pc" "har_scratch none"; do set -- $M; SM=$2; [ "$2" = shuffled ] && SM=shuffled; CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --task har --method $1 --pretrained $PS --scene-mode $SM --run-name V2HAR_$(echo $1 | sed s/har_//)_$2; done
# 卡 1：PPLCNT 8 条（同式样，--task pplcnt，run 前缀 V2PPLCNT；scratch 免 --pretrained）
# 卡 2：PPLID 8 条（同式样，--task pplid，run 前缀 V2PPLID）
```
（scratch 条目不带 --pretrained；probe_shuffled 标可选。逐条展开版见 §13.6b。）

### 13.6b 逐条命令（scratch 无 --pretrained）

```bash
PS=pc_checkpoints/PC_pc_sionna/last.pth
B="conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py"
# --- 任务循环替换 TASK/RUNPRF/TAG ---
# 卡 0 HAR：
CUDA_VISIBLE_DEVICES=0 $B --task har --method har_probe --pretrained $PS --scene-mode pc --run-name V2HAR_probe_pc
CUDA_VISIBLE_DEVICES=0 $B --task har --method har_probe --pretrained $PS --scene-mode none --run-name V2HAR_probe_none
CUDA_VISIBLE_DEVICES=0 $B --task har --method har_probe --pretrained $PS --scene-mode shuffled --run-name V2HAR_probe_shuffled
CUDA_VISIBLE_DEVICES=0 $B --task har --method har_finetune --pretrained $PS --scene-mode pc --run-name V2HAR_ft_pc
CUDA_VISIBLE_DEVICES=0 $B --task har --method har_finetune --pretrained $PS --scene-mode none --run-name V2HAR_ft_none
CUDA_VISIBLE_DEVICES=0 $B --task har --method har_finetune --pretrained $PS --scene-mode shuffled --run-name V2HAR_ft_shuffled
CUDA_VISIBLE_DEVICES=0 $B --task har --method har_scratch --scene-mode pc --run-name V2HAR_scratch_pc
CUDA_VISIBLE_DEVICES=0 $B --task har --method har_scratch --scene-mode none --run-name V2HAR_scratch_none
# 卡 1 PPLCNT：--task pplcnt，前缀 V2PPLCNT（8 条同式样）
# 卡 2 PPLID：--task pplid，前缀 V2PPLID（8 条同式样）
```

### 13.7 v2 结果（待人工运行后填）

| task | probe_pc | probe_none | probe_shuffled | ft_pc | ft_none | ft_shuffled | scratch_pc | scratch_none |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| har | 0.157 | 0.143 | 0.149 | 0.162 | **0.302** | 0.126 | 0.126 | 0.139 |
| pplcnt overall | 0.086 | 0.253 | 0.107 | 0.638 | 0.439 | 0.693 | 0.129 | 0.183 |
| pplcnt macro | 0.277 | 0.337 | 0.297 | 0.239 | **0.411** | 0.223 | **0.363** | 0.312 |
| pplid | 0.038 | 0.034 | 0.033 | 0.027 | 0.029 | 0.023 | 0.033 | 0.021 |

（majority 基线：har 0.152 / pplcnt 0.906 / pplid 0.024；pplcnt 判读以 macro 为主。）

**诊断（TB 训练曲线，排除管线故障）**：V2HAR_ft_none train acc 0.137→**0.732**（loss 2.25→0.74）而 test 0.302；V2PPLID_ft_pc train **0.508** 而 test 0.027（chance）——管线可正常拟合训练窗，**问题是跨生产泛化**，不是数据/训练故障。

**三轴判读（D75）**：
① **预训红利：三任务全线为负或无**。har probe_pc 0.157 < scratch_pc 0.126?（+3.1pp，噪声级）；har ft_pc 0.162 ≪ ft_none 0.302；pplcnt ft macro 0.239/0.411；pplid 全线 chance——与 v1（ft+pc +7.7pp）完全反转。
② **条件化增益：不存在或为负**。har ft 挡 pc−none = **−14.0pp**（v1 +5.4pp、room638 +4.2pp 的符号翻转）；pplcnt ft macro pc−none = **−17.2pp**；probe 层三挡无差异且 shuffled≈pc（har 0.149/0.157）——冻结层无内容读取。pplcnt ft_shuffled overall 0.693 **>** ft_pc 0.638：错配点云竟更好，点云分支在 ft 期是过拟合噪声源而非信息源。
③ **反捷径**：shuffle 无坍缩（处处 ≈ 或 > pc）——pc 支路内容未被读取。
**任务级**：pplcnt 少数类塌缩（ft_pc 每类 4–14%，加权 CE 未防住 ft 期多数类回塌）；pplid 全线 chance——身份=体型±8% 抖动+步态尺度，经"2/7 RX × 1–8% 扰动"不可辨识，README §10.3 预警在库内即兑现。

**更正（2026-12-06，人工质询"2500 预训是否从未带来收益"后盘面复核）**：上文"预训红利三任务全线为负或无"**不准确**——漏算了 none 挡：v2 raw **ft_none−scratch_none = har +16.3pp（0.302 vs 0.139）/ pplcnt macro +9.9pp（0.411 vs 0.312）**，为正且不小。修正后 v2 raw 红利口径：probe 挡 ≈0/微负、**ft_none 挡 +16.3/+9.9 正**、ft_pc 挡 +3.6/−12.4（pc 条件化预训在 pplcnt 上反而低于 pc-scratch——原始域 pc 分支 ft 期过拟合）。此前判读聚焦 probe 与 ft_pc 对而漏看 ft_none 对，如实更正。
**根因定语（与 v1 对照）**：v1 高分（scratch 0.646）建立在**非物理人体项主导**（基线的 100–600×）之上；v2 物理校准（扰动 1–8%）暴露当前协议（mean-pool 头 + 24 patch tokens + channel_std）**读不出微扰信号**——train 0.73/test 0.30 的鸿沟说明模型在记忆生产特异签名（房间×站位×速度×镜像×clip 变体的组合指纹），而非活动/人数/身份的物理特征。**这是信号可学习性瓶颈，不是"点云条件化无用"的证据**——条件化问题被卡在它上游。
**下一步候选（按性价比）**：a) **去基线特征**（Δcsi = 窗 − 空室基线（数据集自带 baselines/））——把 1–8% 扰动升为主信号，协议需声明"已知空室"先验；b) 通道映射消差（7RX 全用 896 / rx0-only 128 / 挑链路最近 RX）；c) 时序保真（patch_t 100→30 → 80 CSI tokens，减少帧均值化抹掉微扰动态）；d) pplcnt 少数类塌缩专析。

### 13.8 v2 信号可读性探针轮：去基线 × 时序保真（a+c，2026-12-06，人工批准）

**动机（D75 判读的直接后续）**：v2 物理校准暴露当前协议读不出 1–8% 微扰（train 0.73/test 0.30 跨生产鸿沟）；条件化问题被上游信号瓶颈卡住。本轮把信号显式化再回到条件化：
- **a) Δcsi 特征**：`|窗 CSI − 空室基线|`（baselines/room<r>_L<l>.npz['csi']，含漫散射口径，同 (room,layout) 逐窗相减）。**协议声明：等价"已知空室"先验**——基线是数据集自带字段，室内路由器场景合理（部署时厂商可预采集空室图）。实测量级：静态基线移除后逐帧相对动态 **0.026 → 0.523（20×）**，扰动成为信号主体（典型窗 |Δcsi| 比原 |csi| 小 30×；近零基线房间 Δ≈原样，无害）。
- **c) patch_t 100→30**（0.3s/token）：CSI tokens 24→80（grid (8,10)），减帧均值化对微扰动态的抹除。
- 实现：reader/downstream `delta_baseline` 开关（`--delta-baseline` 或 config `data.delta_baseline`），stats 缓存加 `_db` 后缀；新 config `configs/sionna_har_v2_db.yaml`。冒烟通过（transfer 324/15 同款、Δ stats 缓存已建 `sionna_har_v2_stats_har_db.npz`）。

**命令手册**（先跑 har+pplcnt 探针；pplcnt 看 macro；scratch 为可学性下界）：

```bash
PS=pc_checkpoints/PC_pc_sionna/last.pth
# 卡 0：HAR（5 条）
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --config configs/sionna_har_v2_db.yaml --task har --method har_probe    --pretrained $PS --scene-mode pc   --run-name V2DBHAR_probe_pc
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --config configs/sionna_har_v2_db.yaml --task har --method har_probe    --pretrained $PS --scene-mode none --run-name V2DBHAR_probe_none
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --config configs/sionna_har_v2_db.yaml --task har --method har_finetune --pretrained $PS --scene-mode pc   --run-name V2DBHAR_ft_pc
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --config configs/sionna_har_v2_db.yaml --task har --method har_finetune --pretrained $PS --scene-mode none --run-name V2DBHAR_ft_none
CUDA_VISIBLE_DEVICES=0 conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --config configs/sionna_har_v2_db.yaml --task har --method har_scratch --scene-mode none --run-name V2DBHAR_scratch_none
# 卡 1：PPLCNT（5 条，--task pplcnt、前缀 V2PPLCNT）
```
（tokens 88→144，probe ~40min / ft·scratch ~2h；单卡 5 条 ≈ 5.5h。）

**判读标准（预注册）**：Δ 特征若有效，scratch_none / ft_none 应显著超过 D75 同挡（har 0.139/0.302、pplcnt macro 0.312/0.411）——超过 = 信号可读性瓶颈确认且部分解除，条件化矩阵值得在 Δ 域重跑；未超过 = 协议仍读不出（转 b/d：通道映射消差 / 时序头重设计）。

**结果（2026-12-06，人工执行 10 条；majority 基线 har 0.152 / pplcnt 0.906，pplcnt 看 macro）**：

| task | probe_pc | probe_none | ft_pc | ft_none | scratch_none |
|:--|:--|:--|:--|:--|:--|
| har | 0.283 | 0.279 | 0.563 | **0.592** | **0.589** |
| pplcnt overall | 0.590 | 0.588 | 0.889 | 0.893 | 0.890 |
| pplcnt macro | 0.352 | 0.369 | **0.469** | 0.424 | **0.450** |

**判读（预注册兑现）**：
① **信号可读性瓶颈确认且大幅解除（a+c 判定：通过）**——scratch_none har 0.139→**0.589（+45.0pp）**、pplcnt macro 0.312→**0.450（+13.8pp）**；ft_none har 0.302→**0.592（+29.0pp）**。训练曲线同时康复：scratch train 0.352（原始特征 20ep 不收敛）→ **0.873**。v1 式高分在物理校准语料上被 Δ 特征找回来了。
② **条件化轴（次级观察，本轮未预注册主判）**：pplcnt ft 挡 macro pc−none = **+4.5pp**（0.469 vs 0.424；每类看 4p +17pp/3p +4pp/2p −2pp，主导项 4p 的 84 窗 σ≈5.5pp → ~1.4σ 边缘级）——**v2 域首个正条件化信号**；har ft 挡 **−2.9pp**（n=2436 σ≈1pp，显著小幅为负）；probe 层两任务 pc≈none——冻结层零样本条件化在第三语料仍不存在。
③ **预训红利未闭合**：ft_none 0.592 ≈ scratch_none 0.589（+0.3pp≈0；本轮缺 scratch_pc，ft_pc−scratch_pc 无法计算）。
**机理注意（Δ 与 pc 的信息冗余）**：Δ 特征已经把静态房间签名从 CSI 里减掉——它本身内嵌了"房间条件化"的一部分；Δ 域测 pc 条件化增益是在检验"残余几何信息"，比原始域更严苛。har ft −2.9pp 与此自洽（条件化部分冗余）。
**每类明细**：har ft_none jog 0.70/stand_idle 0.87 强、sit_down 0.28/fall 0.33 弱（过渡/单发类仍有难度）；pplcnt ft_pc 的增益几乎全在 4p（0.46 vs 0.29）。
**收口缺口（4 条即可闭合）**：scratch_pc ×2（预训红利轴）+ ft_shuffled ×2（pplcnt +4.5pp 是否几何内容；har −2.9pp 是否冗余效应复现）——闭合后再决定 Δ 域全矩阵或转 d（时序头重设计）。

**收口结果（2026-12-06，人工补跑 4 条）**：
- **预训红利轴闭合：无红利**。har ft_pc 0.563 vs scratch_pc 0.569（**−0.6pp**）；pplcnt ft_pc macro 0.469 vs scratch_pc 0.442（+2.7pp，噪声级）。
- **反捷径轴闭合：未过**。har ft_shuffled 0.553 ≈ ft_pc 0.563（−1.0pp，无坍缩）→ pc 内容未被读取，−2.9pp 的 pc−none 负值 = 冗余/噪声拖累；pplcnt ft_shuffled macro 0.448，落在 ft_pc 0.469 与 ft_none 0.424 之间（错配回落一半，~1σ）→ **+4.5pp 增益性质不定（弱几何内容或噪声），不足以宣称**。
**Δ 域三轴终判**：① 信号可读性瓶颈解除（a+c 主成果，稳固）；② 预训红利 = 0（两任务一致）；③ 条件化 = har 负、pplcnt 边缘未过严判——**条件化正价值未能在自合成语料稳定复现**（v2 域最强证据仍只有边缘级 pplcnt ft 信号）。
**跨语料条件化证据总账（Phase PC+HAR-SYN 收束）**：room638（真实单房间）probe +12.6pp/ft +4.2pp 双正 = 最强证据；v1（非物理扰动）ft +5.4pp 过反捷径；v2 raw 全负；v2 Δ 边缘。**唯一稳定模式：条件化价值只在"模型 otherwise 不知道环境"的冻结/跨域口径出现，且从未在物理校准的合成域被严判确认。**
**下一步方向（条件化研究的前移）**：当前生产级划分 train/test 房间高度重叠（785 实例 ≈3.9 生产/实例）——"知道房间"部分可背。条件化假设的真正检验是**留房划分（loso-room）**：留出 ~80 间全新房间做 test，模型必须泛化到未见环境——pc 条件化若有效，应在此处兑现（Δ/raw 双域对照）。这是比 Δ 域全矩阵更直接命中研究问题的实验。

### 13.9 loso-room：未见房间泛化口径（条件化假设的正检验，2026-12-06 人工批准）

**动机（人工批注）**："检验点云能不能帮助模型在未见过的房间上提升性能"。生产级划分下 train/test 房间高度重叠（785 实例 ≈3.9 生产/实例），"知道房间"部分可背——条件化增益被稀释。条件化假设的真正检验 = 留出全新房间：**80/400 间留出做 test**（seed 3407+41；实测 har test 3575 窗每类 103–455、pplcnt test 3932 窗少数类 84–147，房间交集 0）。实现 = corpus `room_holdout` + 下游 `--split room`，stats 缓存加 `_room` 后缀。
**预训基座决策（人工问询后定）**：**保留 PC_pc_sionna**——此前"红利 = 0"均产生于训练房间覆盖 test 房间的划分（场景支路与训练房间冗余）；loso-room 是预训跨房间泛化价值首次可被检验的口径。probe 挡保留于 Δ 域（room638 唯一大正效应是 probe 口径；零样本未见房间 = 其胜出口径），raw 域不跑。
**矩阵**：Round A = Δ 域（har/pplcnt × probe_pc/none + ft_pc/none + scratch_pc/none，12 条）；Round B = raw 域 ft/scratch 4 挡（8 条，A 出结果后跑）。判断轴：① pc−none（ft 口径 = 未见房间条件化检验；probe 口径 = 零样本）② ft_pc−scratch_pc（预训×loso 交互）③ 与 D75 生产级划分对照（条件化增益是否被房间重叠稀释）。

**命令手册（Round A，先 nvidia-smi 挑卡）**：

```bash
PS=pc_checkpoints/PC_pc_sionna/last.pth
C="conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --config configs/sionna_har_v2_db.yaml --split room"
# 卡 0 HAR（6 条）：
CUDA_VISIBLE_DEVICES=0 $C --task har --method har_probe    --pretrained $PS --scene-mode pc   --run-name V2RHAR_probe_pc
CUDA_VISIBLE_DEVICES=0 $C --task har --method har_probe    --pretrained $PS --scene-mode none --run-name V2RHAR_probe_none
CUDA_VISIBLE_DEVICES=0 $C --task har --method har_finetune --pretrained $PS --scene-mode pc   --run-name V2RHAR_ft_pc
CUDA_VISIBLE_DEVICES=0 $C --task har --method har_finetune --pretrained $PS --scene-mode none --run-name V2RHAR_ft_none
CUDA_VISIBLE_DEVICES=0 $C --task har --method har_scratch --scene-mode pc   --run-name V2RHAR_scratch_pc
CUDA_VISIBLE_DEVICES=0 $C --task har --method har_scratch --scene-mode none --run-name V2RHAR_scratch_none
# 卡 1 PPLCNT（6 条，--task pplcnt、前缀 V2RPPLCNT）
```

**结果（2026-12-07，人工执行 12 条）**：

| task | probe pc/none | ft pc/none | scratch pc/none | majority |
|:--|:--|:--|:--|:--|
| har | 0.299 / 0.294 | 0.577 / 0.591 | 0.584 / 0.594 | 0.127 |
| pplcnt overall | 0.556 / 0.557 | 0.857 / 0.902 | 0.845 / 0.853 | 0.909 |
| pplcnt macro | 0.340 / 0.336 | 0.478 / 0.467 | 0.496 / 0.491 | — |

**判读（预注册兑现）**：
① **未见房间条件化 = 零到负（全口径）**：har ft pc−none = **−1.4pp**、probe +0.6pp（噪声）；pplcnt ft overall −4.5pp / macro +1.1pp（每类：4p +7pp 但 1p −5pp）。**"房间重叠稀释条件化"假设被证伪**——留房后条件化依旧不兑现。
② **预训×loso 交互 = 0**：ft_pc−scratch_pc har −0.7pp / pplcnt macro −1.8pp（scratch macro 反超 ft）；ft_none−scratch_none ≈ −0.3pp。2500 场景预训在 loso 口径下同样无红利——其场景支路的跨房间价值未兑现。
③ **意外发现（重要）**：loso 的 ft_none 与生产级划分几乎逐位持平（har 0.591 vs 0.592、pplcnt overall 0.902 vs 0.893）——**Δ 特征 + 本协议下"未见房间"几乎零泛化代价，房间是可交换量**。模型根本不依赖房间身份，这同时解释了 pc 条件化为何处处为零：**任务标签（活动/人数）经 Δ 显式化后与房间几何解耦，环境信息对这些目标无增量信息**。
**v2 条件化调查收官**：raw（瓶颈）/ Δ（prod + loso，probe/ft/scratch 全口径）× 三任务，pc 条件化无一处过严判——合成域内条件化研究可以收束：**在"人体扰动已显式化、房间可交换"的物理校准域，环境点云对这些感知目标不提供可测增益**。条件化正价值的全部证据仍集中于 room638（真实、单房间、冻结 probe +12.6pp，test=48 小样本——其稳健性成为整个条件化叙事的最后一根支柱，值得多 seed 复验）。

### 13.10 收尾线 A/B：room638 多 seed 复验 + raw 域 loso（2026-12-07，人工执行）

**A. room638 多 seed（18 类 all 域 probe，3408/3409/3410 × pc/none）**：
- 逐 seed Δ：3408 +0.0pp / 3409 +0.0pp / 3410 +1.8pp；**3-seed 均值 pc 0.349±0.022 vs none 0.343±0.024，Δ = +0.6pp**。
- **all 域支柱倒塌**：单 seed 的条件化正信号在该口径下不复存在。注意口径细节：18 类 all 域的历史值本就只有 +2.1pp（D71 B 域 +2.1pp）；+12.7pp 出自 **C 域（双人 9 类，test=47）单 seed**（0.553 vs 0.426）——该支柱的精确复验待做（`--domain C --violence include` × 2 seed × pc/none，4 条）。
**B. raw 域 loso（最后一块合成拼图）**：
- har ft_pc **0.125** vs ft_none **0.288**（**−16.3pp**，pc 大幅拖累）；scratch_pc 0.189 > scratch_none 0.104。
- pplcnt ft_pc overall 0.636 vs ft_none 0.392（+24.4pp）但 macro 仅 0.322 vs 0.286（+3.6pp——pc 把预测推向多数类）；scratch_pc overall 0.062 异常（训练发散，弃读）。
- **raw+loso 不能拯救条件化**：无一处干净的 pc 增益；ft_none 未见房间（har 0.288）与生产级（0.302）基本持平——房间可交换性在 raw 域同样成立。
**合成域调查（v2）终局**：raw/Δ × prod/loso × probe/ft/scratch × har/pplcnt/pplid 全口径，pc 条件化零正结果（本轮 B 的表观 overall 增益经 macro 解剖为多数类偏移，且 scratch 发散）。**整条点云条件化研究线的正面证据收敛为一个待复验点：room638 C 域单 seed +12.7pp。**

### 13.11 终审：最后一根支柱的复验与整线收束（2026-12-07）

**C 域精确复验（含历史考古）**：历史 +12.7pp 出自 **13 类纪元的 C 域 6 类**（approach/leave/handshake/highfive/pointleft/pointright，n_train 259 / **n_test 47**，单 seed 3407，0.553 vs 0.426）。当前协议（18 类合并后 9 类，n_test 82）三 seed：
| seed | pc | none | Δ |
|:--|:--|:--|:--|
| 3407（本轮补跑） | 0.390 | 0.354 | +3.6pp |
| 3408 | 0.402 | 0.390 | +1.2pp |
| 3409 | 0.366 | 0.390 | **−2.4pp** |
| **均值** | 0.386 | 0.378 | **+0.8pp（波动 −2.4~+3.6）** |
**支柱倒塌定案**：+12.7pp 是"最小 test 集（47）× 单 seed × 旧 6 类纪元"的联合伪影；当前协议下 Δ 均值 +0.8pp、跨 seed 摆动 −2.4~+3.6pp——与零不可区分。

**整线终审（Phase B → Phase PC → room638 → HAR-SYN v1/v2）**：
- **条件化（环境点云进 encoder）**：seed 控制后全线无稳健增益——room638 多 seed 归零（本节）、v1 正信号属非物理语料+单 seed、v2 全口径零负（§13.7–13.10）。"3D 环境信息帮助 CSI 感知"作为 encoder 条件化机制**在现有全部实验口径下不成立**。
- **存活的稳健结论**（本线的真实产出）：
  1. **Δ 特征（去基线）协议**：物理校准合成 CSI 的信号可读性解锁（har 0.589 / pplcnt overall 0.90，未见房间口径）——信号工程的有效性样本；
  2. **房间可交换性**：未见房间零泛化代价（Δ 与 raw 双域确认）——环境信息对该任务族无增量信息的强证据；
  3. **评测纪律**：单 seed + 小 test 的正结果全部被证伪（+12.7pp → +0.8pp）——本线最大方法论教训；
  4. 环境信息的有效注入通道是**数据生成侧**（环境感知的合成语料本身），而非运行时 encoder 条件化——v2 语料即是证明。

### 13.12 chver=4 接入与干净重跑判读（D76–D84 补记 + 待办 2/3/4 判读，2026-12-13）

**背景（生成机移交，11 commits e19dae6→bb7accc 已 pull）**：D81 接收机等效观测层证伪 + detrend 去静态口径；D82 PI 基座级标签（18 类，剔 3 近重复基座）+ PC 扩容 300/档；D83 PC 站位修正（非首位人体层级走廊）；D83b 多径遮挡（人体衰减房间 specular 路径，baselines/*_paths.npz ×800）+ CAL RT 锚定 0.02→0.0026；channel_std 缓存按 `_c<chver>` 区分（f22f20a）。数据 chver=4：3756 生产 / 23,268 窗（raw 46,536 行含重做重复，读取层去重）/ baselines 800+800。PI 终局（D82/D83b）：42 类与 18 基座级 Δ/dev 均 ≈ 随机——**PI 在当前身份库（仿射缩放克隆）下不可成立**，重开条件 = 第二形体资产。

**待办 2 干净重跑判读（chver=4 + `_c4` 缓存）**：
| 口径 | har scratch | pplcnt scratch（overall/macro） | 2p 召回 |
|:--|:--|:--|:--|
| db（Δ 诊断上界） | **0.447/0.408** | —（对照臂缺失，见下） | — |
| detrend（去 D̄） | 0.270/0.233 | 0.554/0.354 | **0.03** |
| dev（部署可得） | 0.228/0.194 | 0.520/0.325 | **0.04** |
- detrend 动态类近全灭确认（wave/type/sit_down/fall = 0/0/0/0）——移交 §3.2 结论在干净缓存下成立；其 overall 0.270>dev 0.228 纯由静态类（walk 0.57/stand_idle 0.76）撑起。
- **dev 与 db 的差距（har 0.228 vs 0.447）= 部署可得性的代价度量**（22pp）。
- **待办 3 触发**：干净缓存下 2p 召回仍 ≈0（detrend 0.03/dev 0.04）→ 按 D83b 预注册判据，**2p 瓶颈确认为"求和阴影饱和"表示层限制**——数据侧无单一旋钮，转模型侧（相位输入）或任务侧（序数回归），待人工决策。
- pplid 基座级 db 0.057 / dev 0.049 ≈ 随机 0.056 —— PI 终局复核一致。
- chver4 vs chver3 的 db 口径：har 0.447 vs 0.589——CAL RT 锚定 + 多径遮挡使人体扰动更小更真实，Δ 上界随之收窄。

**待办 4 判读（PC_v2har 域内预训 60ep，loss 0.192→0.090 收敛正常）**：
| 下游 | ft_v2pre | scratch | 差值 |
|:--|:--|:--|:--|
| har db | 0.309 | 0.447 | **−13.8pp** |
| har dev | 0.237 | 0.228 | +0.9pp |
| pplcnt db | 0.580/0.386 | **缺对照臂** | — |
| pplcnt dev | 0.507/0.286 | 0.520/0.325 | −1.3pp/−3.9pp macro |
**v2 域内预训收益判定：负或零（判据 ≥+3pp 全未达）**。har db 的显著负迁移机理：预训语料 = **raw 幅度**（sionna_har_v2_pc_data 复制 v1 方法，未实现 dev/detrend/db input_mode），tokenizer 几何与下游逐位一致 → **近全量迁移把 raw 域表征整体带入 Δ 域下游**（|Δcsi| 量级小 30×、局部谱结构不同）——域失配 × 全量迁移 = 负迁移。D84 设计缺口：缺 raw 下游对照臂（域匹配情形未测）。
**崩溃诊断**：V2D83b{HAR,PPLCNT}_scratch_pc 两目录中断（仅 config+单 events）；同命令 2-epoch 复现**成功**——非代码 bug，环境性中断；待清理重跑。

### 13.13 chver=4 点云收益正式判定（V2D85 批 1，2026-12-13 人工执行；判据 ≥+3pp）

Δ 域 × 生产级划分 × PC_v2har（ft 臂，与 V2D84 ft_none 同 ckpt 隔离点云效应）+ PC_pc_sionna（probe 零样本臂）：

| 臂 | har | pplcnt |
|:--|:--|:--|
| scratch_pc vs scratch_none | 0.419/0.375 vs 0.447/0.408 → **−2.8pp**（macro −3.3pp） | 0.568/0.408 vs 0.561/0.388 → +0.7pp（macro +2.0pp） |
| **ft_pc vs ft_none（点云收益主判）** | 0.313/0.287 vs 0.309/0.277 → **+0.4pp** | 0.571/0.397 vs 0.580/0.386 → −0.9pp / **macro +1.1pp** |
| ft_shuffled（反捷径） | 0.335 **>** ft_pc 0.313（无坍缩，错配更高） | macro 0.367 < 0.397（回落 −3.0pp，但 ft_pc 本身仅 +1.1pp） |
| probe_pc vs probe_none（PC_pc_sionna 零样本） | 0.208 vs 0.213 → −0.5pp | （批 1 未含 pplcnt probe） |

**判定：chver=4 上点云收益 = 零到负，判据 ≥+3pp 全未达**；唯一超阈项为 har 交互 −2.8pp（负方向）。pplcnt ft_shuf 的 macro 回落（−3.0pp）方向正确但基数不足（ft_pc 仅 +1.1pp），不构成正判定。**与 chver3 终审（§13.11）完全一致**——信道保真改造（chver=4）不改变结论。
**chver=4 收束**：① 预训收益（域际 PC_pc_sionna / 域内 PC_v2har）= 零/负（域内还因 raw→Δ 域失配出现 −13.8pp 负迁移）；② 点云收益 = 零到负（prod 划分全口径）；③ 2p 可分性 = 表示层限制（转模型/任务侧待决策）；④ PI = 身份库限制不可成立。**v2 语料三任务的存活产出 = Δ 特征协议（0.447）+ dev 部署代价度量（22pp）+ 房间可交换性 + 多 seed 纪律**。

### 13.14 v2 预训 → room638 跨语料迁移（人工问询后新开，2026-12-13；判据预注册）

**动机**：PC_v2har（v2 域内预训，D84）从未接到 room638 真实下游（全库核实：room638 预训源仅 PC_pc_sionna/PC638_self/对照臂）。v2 预训 = HAR 任务族（时序幅度）+ 400 间合成房间场景支路——与 2500 定位域预训（D71 测过，self > sionna_pc）相比是未测的更近任务域。
**协议**：18 类 all 域、`--seed 3408/3409/3410`（与 §13.10 sionna_pc 多 seed 锚点同 seed 集）、臂 = {probe_pc, probe_none, ft_pc, ft_none}。迁移深度与 PC_pc_sionna 逐位同款（tokenizer 重初始化 + blocks/场景支路迁移）。
**判据（预注册）**：① 条件化 = v2pre 多 seed pc−none 均值（≥+3pp）；② 跨域预训质量 = v2pre-pc 多 seed 均值 vs sionna_pc 锚点 0.349±0.022（§13.10）；③ 参照：PC638_self D71 单 seed（B 0.438/C 0.617，挂账不判）。
**命令**（12 条）：
```bash
CK=pc_checkpoints/PC_v2har/last.pth
R="conda run -n xfi --no-capture-output python har_room638_downstream.py --pretrained $CK"
# 卡 0（seeds 3408+3409，8 条）：
for S in 3408 3409; do
CUDA_VISIBLE_DEVICES=0 $R --method har_probe    --scene-mode pc   --seed $S --run-name V2PRHAR_probe_pc_S$S
CUDA_VISIBLE_DEVICES=0 $R --method har_probe    --scene-mode none --seed $S --run-name V2PRHAR_probe_none_S$S
CUDA_VISIBLE_DEVICES=0 $R --method har_finetune --scene-mode pc   --seed $S --run-name V2PRHAR_ft_pc_S$S
CUDA_VISIBLE_DEVICES=0 $R --method har_finetune --scene-mode none --seed $S --run-name V2PRHAR_ft_none_S$S
done
# 卡 1（seed 3410，4 条）：
for S in 3410; do
CUDA_VISIBLE_DEVICES=1 $R --method har_probe    --scene-mode pc   --seed $S --run-name V2PRHAR_probe_pc_S$S
CUDA_VISIBLE_DEVICES=1 $R --method har_probe    --scene-mode none --seed $S --run-name V2PRHAR_probe_none_S$S
CUDA_VISIBLE_DEVICES=1 $R --method har_finetune --scene-mode pc   --seed $S --run-name V2PRHAR_ft_pc_S$S
CUDA_VISIBLE_DEVICES=1 $R --method har_finetune --scene-mode none --seed $S --run-name V2PRHAR_ft_none_S$S
done
```
**结果（2026-12-15，人工执行 12/12）**：

| seed | probe_pc | probe_none | ft_pc | ft_none |
|:--|:--|:--|:--|:--|
| 3408 | 0.365 | 0.359 | 0.401 | 0.467 |
| 3409 | 0.293 | 0.323 | 0.473 | 0.377 |
| 3410 | 0.311 | 0.287 | 0.479 | 0.449 |
| **均值±std** | **0.323±0.031** | **0.323±0.029** | **0.451±0.035** | **0.431±0.039** |

**判定（预注册兑现）**：
① **条件化：不成立**。probe 多 seed pc−none = **0.0pp**（逐 seed：−0.6/+3.0/+2.4）；ft = +2.0pp（逐 seed 摆动 **−6.6/+9.6/+3.0**——单 seed 观察完全不可靠的又一实证）。双双低于 +3pp 判据。
② **跨域预训质量：v2pre ≈ sionna_pc（相当、略低）**。probe v2pre-pc 0.323±0.031 vs sionna_pc 0.349±0.022 → **−2.6pp（~1σ 内）**；v2pre-none 0.323 vs 0.343 → −2.0pp。**任务族更近的合成预训（HAR 时序幅度）没有带来更好的真实域迁移**——"预训域与下游任务族的距离"不是决定迁移质量的主变量。
③ ft 臂（0.451/0.431）与 scratch 单 seed 锚点 0.413（D73，挂账）相比 +1.8~3.8pp——预训收益在真实域同样弱于判据。
**整线终局（Phase B→PC→room638→HAR-SYN v1/v2→跨语料迁移）**：合成预训与点云条件化的全部价值假设——域内预训收益、点云条件化收益、跨域迁移优势（任务族匹配）——**至此全部检验完毕且均不成立**。room638 下游预训源四臂（2500 定位域 / v2 HAR 域 / self / scratch）在多 seed 口径下落在同一误差带内（probe 0.32–0.35、ft 0.43–0.45）。

### 13.15 pplcnt 2p 任务侧方案：序数回归（D85，2026-12-15 人工选定，判据预注册）

**背景**：13.12 待办 3 确认 2p 可分性为表示层限制（dev/detrend 口径 2p 召回 0.04/0.03）；人工决策先试任务侧序数回归（改动小、直接缓解 1p 多数类先验）。**基线澄清**：2p≈0 的问题在 **dev/detrend（部署口径）**；db 诊断口径 2p 召回 0.10–0.19（V2D85PPLCNT scratch_pc/none/ft_pc）——序数回归的主战场 = **dev**。
**实现**：`--head ordinal`（仅 pplcnt）：累积 logit 头 mean-pool→LN→Linear(dim, K−1=3) 输出 P(y>k)，plain BCEWithLogits（无类权——累积形式自带再平衡：P(y>1) 的正例占比 28% vs 单类 2p 的 3%）；预测 = 期望秩 Σσ(z_k)+1 四舍五入；新增指标 **MAE(人数)**。编码器协议不变（scratch_none 先隔离损失函数效应）。
**判据（预注册）**：
- 主判：**dev 口径 2p 召回 0.04 → ≥0.15 为有效**（生产级 test 2p=147 窗，±1 样本≈0.7pp）
- 次判：dev macro 不低于 CE 锚点 0.325 − 2pp；db 口径 2p（锚点 0.19）不劣化
- 有效 → 扩展 ft/pc 臂；无效 → 表示层限制实锤（序数也不解决），转模型侧相位输入
**命令**（2 条，scratch_none 隔离损失效应）：
```bash
C="conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --head ordinal"
CUDA_VISIBLE_DEVICES=0 $C --config configs/sionna_har_v2_dev.yaml --task pplcnt --method har_scratch --scene-mode none --run-name V2ODPPLCNT_scratch_dev
CUDA_VISIBLE_DEVICES=1 $C --config configs/sionna_har_v2_db.yaml  --task pplcnt --method har_scratch --scene-mode none --run-name V2ODPPLCNT_scratch_db
```
**结果（待人工运行后填）**：

| 口径 | overall | macro | MAE(人数) | 2p 召回 | 对照（CE） |
|:--|:--|:--|:--|:--|:--|
| dev | — | — | — | — | 0.520 / 0.325 / 2p 0.04 |
| db | — | — | — | — | 0.561 / 0.388 / 2p 0.19 |

**D85 结果（2026-12-15，人工执行 2 条）与判定：部分有效**：
| 口径 | overall | macro | MAE | 2p 召回 | 4p 召回 |
|:--|:--|:--|:--|:--|:--|
| dev ordinal | 0.570 | 0.300 | 0.673 | **0.47**（0.04→，判据 ≥0.15 大幅达标 ✓） | **0.0**（CE 0.44 ✗） |
| db ordinal | 0.588 | 0.383 | 0.606 | **0.39**（0.19→ ✓） | 0.12（CE 0.43，−31pp ✗） |
**解读**：累积 logit + 期望秩**精准解决 2p**（1p vs ≥2p 的最难边界被累积再平衡打开），但引入**高端秩塌缩**——稀有顶类（4p 占 4%）下期望秩几乎不出 2（dev 3p/4p 全零、db 4p −31pp）：plain 累积目标的经典"回归到序数尺度均值"病理。次判 dev macro 差 0.5pp 未达。
**D85b 修正（CORN 式条件目标，已实现）**：任务 k 仅在 {y≥k} 子集激活、目标 1{y>k}（阈值各自再平衡）+ 连乘解码 P(y>k)=Π 条件概率（期望秩精确式）。**判据（预注册）**：dev 2p ≥0.15 且 **4p ≥0.30**（恢复 CE 的大部分）且 macro ≥0.325（不低于 CE 锚点）→ 任务侧成功，扩展 ft/pc 臂；4p 仍塌 → 任务侧受限，转模型侧相位输入。
**D85b 命令**：
```bash
C="conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --head ordinal"
CUDA_VISIBLE_DEVICES=0 $C --config configs/sionna_har_v2_dev.yaml --task pplcnt --method har_scratch --scene-mode none --run-name V2OCPPLCNT_scratch_dev
CUDA_VISIBLE_DEVICES=1 $C --config configs/sionna_har_v2_db.yaml  --task pplcnt --method har_scratch --scene-mode none --run-name V2OCPPLCNT_scratch_db
```

**D85b 结果（2026-12-16，人工执行 2 条）：判据未达（4p 仍塌）**：
| 口径 | overall | macro | MAE | 2p | 3p | 4p |
|:--|:--|:--|:--|:--|:--|:--|
| dev CORN | 0.548 | 0.306（<0.325 ✗） | 0.678 | **0.41** ✓ | 0.12 | **0.0** ✗ |
| db CORN | **0.612**（>CE 0.561） | 0.377（−1.1pp ✗） | 0.587 | **0.36** ✓ | **0.33** ✓ | **0.06** ✗ |
CORN 保住 2p、db 3p 恢复、db overall 反超 CE——但 **4p 依旧塌死（0.0/0.06 ≪ 0.30）**：条件分解让 4p 判别"寄生"于三个阈值全对，误差连乘、rank 到不了 4。
**结构性发现**：CE 与序数失败模式精确互补——CE 4p 可分（0.43）但 2p 被多数类先验压死；序数 2p 可分但 4p 死。不平衡的真正结构 = **1p 占 72% 的压倒性先验 + 多人档天然 1:1:1**。
**D85c（层级分解头，任务侧最后一变体，已实现）**：`--head hier`——头 A = 1p vs ≥2p 二分（BCE，72/28）；头 B = {2,3,4} 三分类**仅 ≥2p 窗训练**（天然 1:1:1 均衡 CE）；推理 P(multi)≥0.5 → argmax(B)+2p 否则 1p。**判据（预注册，同 D85b）**：dev 2p ≥0.15 且 4p ≥0.30 且 macro ≥0.325 → 任务侧成功（扩展 ft/pc 臂 + 判 0.5 阈值敏感性）；任一不达 → **任务侧关闭**，转模型侧相位输入。
**D85c 命令**：
```bash
C="conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --head hier"
CUDA_VISIBLE_DEVICES=0 $C --config configs/sionna_har_v2_dev.yaml --task pplcnt --method har_scratch --scene-mode none --run-name V2OHPPLCNT_scratch_dev
CUDA_VISIBLE_DEVICES=1 $C --config configs/sionna_har_v2_db.yaml  --task pplcnt --method har_scratch --scene-mode none --run-name V2OHPPLCNT_scratch_db
```

**D85c 结果（2026-12-16，人工执行 2 条）：判据未达——任务侧关闭**：
| 口径 | overall | macro | MAE | 2p | 3p | 4p |
|:--|:--|:--|:--|:--|:--|:--|
| dev hier | **0.689** | 0.281 ✗ | 0.608 | **0.0** ✗ | 0.08 | 0.11 |
| db hier | **0.686** | **0.340** ✓ | 0.591 | **0.02** ✗ | 0.20 | 0.24（0.30 差 6pp） |
hier 的头 A（1 vs ≥2p 边界）复现了 CE 的多数类压制（true-2p 窗 98% 被判 1p）——**该边界正是"求和阴影饱和"表示层限制所在**（与 13.12 待办 3 结论闭环）；头 B 的均衡三分类（4p 0.11–0.24）证明多人档内部可分性优于序数连乘但不及 CE 的独立原型（0.43）。
**四个损失/架构族的 2p×4p 互补矩阵（db 口径）**：
| 方案 | overall | macro | 2p | 4p |
|:--|:--|:--|:--|:--|
| CE（类频反权） | 0.561 | **0.388** | 0.19 | **0.43** |
| plain 累积 | 0.588 | 0.383 | **0.39** | 0.12 |
| CORN 条件 | **0.612** | 0.377 | 0.36 | 0.06 |
| hier 分解 | 0.686 | 0.340 | 0.02 | 0.24 |
**任务侧收束定语**：四个损失族无一同时满足 2p/4p；CE 仍是 macro 最优；CORN 是 overall/2p/3p 最优工作点（4p 牺牲）。按预注册：**任务侧（序数/层级两族）判定关闭，2p 瓶颈 = 幅度表示的"求和阴影饱和"（多径遮挡后 2p 的可分信息若存在则只在相位里）→ 唯一未试路径 = 模型侧相位输入**。工程量预估：reader 复数表示（re/im 512 通道或幅度+相位双列）、tokenizer 几何变更（预训/下游迁移链路全部重置）、pc_csi_pretrain_v2 同步——约一天实现 + 预训 2–4h + 下游矩阵。

### 13.16 ChannelFM-GT 迁移：环境→基线代理模型（D86，2026-12-19 方案批准；实验待 G1 交付）

**动机（导师决策：回到改进模型，仿真方法非研究重点）**。参考论文：ChannelFM-GT（arXiv 2612.12853）——数字孪生环境（材质感知 3D 点云 (x,y,z,σ,ε,t) + 收发位置辐射图，28GHz/300 Blender 房间/39,900 样本）→ 生成式 Transformer → 信道参数（F1 92.6%、NMSE −13.6dB、60 间未见场景 −12.5dB）。
**迁移分析（全方向枚举，诚实评估）**：不迁移 = 路径集角度网格表示/匈牙利匹配/双端预测/对抗训练（信道重建专属）。可迁移 = **"环境→信道"学习式代理映射思想 + 材质感知点云/收发位置输入表示**。经人工确认（A+D+追加组）：
- **A（主线）环境→空室基线代理模型**：把全项目最大正结果 Δ 特征（§13.8）从"仅诊断（RT 空室基线部署不可得）"变成可部署——学习 G(材质点云, tx, rx) → 基线，部署时 Δ(fm) = |窗 − 预测基线|。监督 = 生成机扩产 RT 基线（**G1 规格 `G1_SPEC_baselines_fm.md`**，2026-12-19 数量对标修订：≥10,800 实例 = v2 400 房无抖动孪生 800 + 新房间池 ≥1000 房×10 布局 10,000；**逐接收样本口径 ≥70,000 超论文 39,900**（论文 = 300 房×133 Rx 位置），房间多样性 4 倍（≥1000 vs 300 间）；（与 v2 400 间零相交），**mat_jitter=0**（材质抖动数值未落盘，对代理是不可恢复标签噪声——无抖动 = 干净监督且与部署假设一致）；其余求解设置与 chver4 逐项一致）。竞品 = dev（现役可部署口径）与 Δ(rt)（诊断上界）。
- **D（附带）收发几何条件化**：[tx,rx0,rx1] 9 维拼分类头（机制如实：人体在链路上的位置模型不可知——期望值小到中，廉价探针）。
- **追加组（人工要求）**：图 1 线 1 条件化架构逐字复制，点云从 xyz 3 维升级为 **8D ChannelFM-GT 环境信息**（xyz+σ/ε/t+辐射强度 I_tx/I_rx，论文 Eq.2 逐点形式；条件化键 = (room,layout) **布局感知**）——检验"信息升级能否翻转条件化负结论"。
- 不做：材质条件化复活原样（与全项目条件化负结果冲突；2.45GHz 材质效应弱于论文 28GHz）、数据引擎（数据侧，导师已降权）。

**实现（全部新文件/小改，sionna_gen 零改动）**：
- `export_har_env_pc_mat.py`：材质感知点云导出——400+ 房间 × 40960 点 × 6 维（xyz+σ/ε/t），材质名经 ITU P.2040 表（**已与本机 sionna 版本 `radio_materials/itu.py` 四参数式逐值核对**：2.452GHz concrete σ=0.0932 / brick 0.0275 / marble 0.0126 / wood 0.0123 / metal 1e7）；房顶**包含**（代理目标是 RT 基线，天花板参与反射——与 v1 条件化点云"不含房顶"约定不同，勿混淆）
- `csi_jepa/fm_baseline.py` + `train_fm_baseline.py` + `configs/fm_baseline.yaml`：代理模型（MatPatchTokenizer 6D + tx/rx token → 2 层融合 Transformer → 每-RX 解码 7×256 + log-RMS 头，0.71M 参数——与扩产后 ≥3200 训练实例匹配）；按房间切分（训练房间与 v2 400 间零相交 = 部署零泄漏）；指标 NMSE（归一化域，论文同式）/复数余弦相似度/**零对照生死判据**（预测训练房均值基线——记忆型模型在未见房间必打不过它）
- `csi_jepa/pointcloud.py`（向后兼容小改）：`build_scene_patches`/`PointPatchTokenizer` 增 `in_dim`（D>3 附加列随 patch 内容携带，位置语义只在 xyz）；`PCSIJEPA` 增 `pc_in_dim`
- `csi_jepa/sionna_har_v2_data.py` + `sionna_har_v2_downstream.py`：`--baseline-source {rt,fm}`（fm 读 `data/fm_baseline_pred/`）、`--env-source {xyz,mat8}`（mat8 = 布局感知 8D 条件化）、`--link-geom`（9 维拼分类头）+ stats 缓存 `_fm`/`_mat8` 后缀
- **冒烟**：8D/3D tokenizer 双向、FmBaselineNet 前向与损失、材质导出单房间（点位材质分布与 metadata 面积加权一致）——全部通过

**批 1 判定标准（预注册，8 条 scratch_none，prod 划分，chver=4）**：
| 组 | 判据 |
|:--|:--|
| A 成功 | Δ(fm) 与 Δ(rt) 差 ≤2pp 且 ≥ dev+3pp（锚点：har Δ(rt) 0.447、dev 0.228；pplcnt Δ(rt) 0.561/0.388、dev 0.520/0.325）|
| A 生死门 | 代理 test 房间 NMSE 显著优于零对照（训练房均值基线）|
| 追加组 | 材质 8D 条件化 ≥ 同配置 none+3pp 或 ≥ xyz-pc 锚点+3pp → 翻转条件化负结论；未达 → 负结论在信息升级后依旧成立（收束）|
| D | ≥+3pp 才算正，否则关闭 |

**限制声明**：代理训练房间与 v2 不相交（对 v2 是真正零样本预测——可部署声明的核心，也意味 NMSE 受零样本约束）；640→≥3200 实例（过拟合风险已由生成机扩产消除）；2.45GHz 材质效应弱于论文 28GHz（材质消融留后续）；room638 真实域桥挂起（无空室基线实测 + RF 口径不兼容——需生成机建 room638 RT 模型，已留待生成机侧）。

**状态**：材质点云导出 400 间完成（`data/har_env_pc_mat/` ~400MB）；代理模型冒烟通过；**待 G1 交付**（生成机按 `G1_SPEC_baselines_fm.md` 扩产 baselines_fm）→ 代理训练 → 批 1 八条下游。

**结果（2026-12-20，人工执行批 1；代理评测见上表）**：

| 组 | har | pplcnt | 判定 |
|:--|:--|:--|:--|
| Δ(fm)（A 核心） | 0.198/0.176 | 0.412/0.290 | **失败**：较 Δ(rt) −24.9pp/−14.9pp·−9.8pp，且低于 dev |
| D link-geom | 0.460（+1.3pp） | 0.598/0.394（+3.7pp/+0.6pp） | 中性偏负，按判据关闭 |
| 追加组 材质 8D 条件化 | 0.417（vs none −3.0pp，vs xyz-pc −0.2pp） | 0.514/0.359（vs none −4.7pp/−2.9pp，vs xyz-pc −5.4pp/−4.9pp） | **不成立** |

**四组终判（D86）**：
① **A 失败：代理零样本误差污染残差**。代理在未见房间 NMSE +1.4 dB / cos 0.39（生死门"弱-中等通过"），这个精度远不足以支撑 Δ(fm)——残差被预测误差污染后不仅输给 Δ(rt)（−24.9pp）还输给 dev（−3.0pp）。**"可部署 Δ"命题在当前代理质量下不成立**；跨差距 6.4 dB（到 train −5.9 dB 的水平）说明 env→CSI 零样本泛化是硬瓶颈，房间多样性 1200 间已不低，扩产边际收益不确定。
② **追加组：条件化负结论在信息升级后依旧成立（收束）**。材质 8D+辐射+布局感知条件化与 xyz-pc 相当或略差（材质通道在 2.45GHz 信息量有限 + 布局感知未带来增益）——"信息升级翻转条件化负结论"被证伪，条件化负结论至此 doubly-confirmed（xyz 稀疏信息与 8D 富信息双双为零/负）。
③ **D 中性关闭**：har +1.3pp / pplcnt overall +3.7pp 但 macro +0.6pp——不满足判据。
**D86 收束叙事**：ChannelFM-GT 的方法学可成功迁移出"有信号的代理"（零对照门通过），但零样本泛化精度不足以下沉到感知收益——**合成域内"可部署 Δ"当前不可行**；条件化负结论经信息升级 doubly-confirmed。整线（条件化/预训/可部署性三问）至此全部闭合为系统性负结果 + 两个存活方法论资产（Δ(rt) 诊断协议、多 seed 纪律）。

**代理模型评测（2026-12-20，150 epochs 训练 loss 0.51→0.15，0.71M 参数）**：
| 房间 | NMSE（归一化域） | 零对照 | cos | 零对照 |
|:--|:--|:--|:--|:--|
| train 400 实例（抽样） | **−5.88 dB** | −0.01 | **0.865** | 0.249 |
| **test 400 实例（未见房间）** | **+1.38 dB** | +0.01 | **0.394** | 0.266 |
**生死门判读：通过（弱-中等信号）**——未见房间 NMSE 优于零对照 1.4 dB、cos +0.13：存在可学习的 env→基线信号，但零样本代价大（train→test 差 7.3 dB；论文 28GHz 同设置差距小得多）。是否足以支撑 Δ(fm) 下游收益 = 批 1 的实验问题。预测基线已 dump（10,800/10,800 → `data/fm_baseline_pred/`）。

### 13.17 相位输入可行性探针（D87，2026-12-20 人工选定；判据预注册）

**背景**：13.15 任务侧关闭后遗留的唯一未试路径——**模型侧相位输入**。机理假设：2p 的可分信息（双人体干涉图样）在复数 CSI 的相位中，幅度表示（|H|，原协议）将其丢弃。
**实现（最小表示切换，损失族不变以隔离表示变量）**：`--input-repr reim`——复数线性表示 rx-major [re|im]×2RX → **(512, 300)**（re/im 线性携带完整相位，无需显式解卷绕）；har_csi 自动覆盖 channels 512 / patch_c 64 → grid (8,10)=80 tokens（与 db 同算力）；损失族 = 加权 CE（与 CE 锚点同款）；stats 缓存 `_reim` 后缀。对照锚点 = 同配置同损失幅度表示（V2D85PPLCNT_scratch_none 0.561/0.388、2p 0.19；V2D83bHAR_scratch_db 0.447/0.408）。
**冒烟**：(512,300) 特征 ✓；re/im 两半均值相关 0.421（≠1，相位结构独立携带）；grid (8,10) ✓；`_reim` stats 缓存已建。
**判据（预注册）**：
- **主判（pplcnt 2p 召回）**：reim ≥0.30（amp 锚点 0.19，+11pp）且 macro ≥0.388 → **相位信息实锤**（扩展：dev 可部署口径 reim、CORN 头组合、reim 域条件化矩阵）
- **主判失败（2p 仍 ≈0.19）**：→ **2p 表示层上限实锤关闭**（幅度与相位双表示均不可分——2p 问题终结，转其他方向）
- har 参照：reim vs amp（0.447/0.408）
**命令**（2 条，scratch_none 隔离表示变量）：
```bash
C="conda run -n xfi --no-capture-output python sionna_har_v2_downstream.py --config configs/sionna_har_v2_db.yaml --input-repr reim"
CUDA_VISIBLE_DEVICES=0 $C --task pplcnt --method har_scratch --scene-mode none --run-name V2D87PPLCNT_scratch_db_reim
CUDA_VISIBLE_DEVICES=1 $C --task har    --method har_scratch --scene-mode none --run-name V2D87HAR_scratch_db_reim
```
**结果（2026-12-21，人工执行 2 条）**：

| task | reim overall/macro | amp 锚点 | Δ |
|:--|:--|:--|:--|
| pplcnt | 0.652/0.379 | 0.561/0.388 | overall +9.1pp / macro −0.9pp |
| har | **0.553/0.540** | 0.447/0.408 | **+10.6pp / +13.2pp** |
| pplcnt 2p 召回 | **0.17** | 0.19 | −2pp |

**判定（预注册兑现）**：
① **主判（pplcnt 2p ≥0.30）失败**：reim 2p = 0.17 ≈ amp 0.19——**2p 表示层上限实锤关闭**：幅度与相位（re/im 线性完整携带）双表示均不可分，2p 问题终结（按预注册转出；两表示的互补失败结构已记录）。pplcnt overall +9.1pp 全部来自 1p（0.66→0.81），macro 持平——人数统计没有从相位获得增益。
② **意外重大正发现：HAR 相位增益 +10.6pp**（0.447→0.553；macro 0.408→0.540）——全项目自 Δ 特征以来最大单点改进。逐类：walk_slow 0.34→**0.76**、fall 0.11→**0.50**、sit_down 0.17→**0.51**、jog 0.35→**0.63**（D69 以来持续垫底的动态类大规模复活）；wave 0.42→0.23/type 0.42→0.25 下降。**机理**：活动判别的主体是身体运动的动态相位调制，re/im 线性表示完整携带（幅度 |H| 把干涉相位抹平）——"相位里才有"的假设对 **HAR 成立**、对 pplcnt 2p 不成立。
**D87 收束与下一步**：① pplcnt 2p 关闭（双表示查毕）；② **HAR reim 表示立即扩展**（ft/可部署 dev 口径/条件化矩阵在 reim 域重测——增益是否可部署、是否与条件化交互）；③ pplcnt 若继续则用 reim+CORN 组合（overall 0.652 已超 CE）。

**D87 扩展结果（2026-12-21，4 条中 2 条 ft 臂因命令缺 --pretrained 作废——本协议中"全量训练"角色本就由 har_scratch 承担，无独立 ft 臂）**：
| 臂 | har | 判读 |
|:--|:--|:--|
| reim + dev（可部署口径） | **0.133**（amp+dev 锚点 0.228） | **相位增益不可部署**：接收机随机化（相位操作/SFO）直接打乱 re/im 结构——复数口径对前端损伤远比幅度敏感（sim-to-real 风险的实证） |
| reim + Δ(rt) + pc 条件化 | 0.562/0.559（vs reim-none 0.553/0.540 → +0.9pp/+1.9pp） | 中性（<+3pp）——**条件化负结论在 reim 域三重确认**（xyz-amp / mat8-amp / reim 三域全零/负） |
**D87 终局**：① HAR 最优点 = **reim + Δ(rt)（诊断口径）0.553/0.540**（+10.6pp/+13.2pp vs 幅度）——增益真实但锁定在诊断口径；② 可部署性检查失败（reim+dev 0.133 < amp+dev 0.228）；③ 条件化三域确认零/负；④ pplcnt 2p 双表示关闭。
**整线结构问题定语（全部证据汇合）**：训练/部署差距是本线**结构性主矛盾**——所有大增益（Δ(rt)、reim）都依赖部署不可得的先验（空室基线/干净复数场），所有可部署口径（dev/detrend）都显著劣化。合成域内"改进模型"未能跨越它；跨越需要前端感知一致的数据生成或真机校准——超出合成语料的能力边界。

**D87b 追加（dev-reim 与 reim 条件化，2026-12-21）**：
| run | overall/macro | 对照 |
|:--|:--|:--|
| reim + dev 随机化（scratch） | **0.133/0.112** | dev+amp 0.228；reim+Δ(rt) 0.553 |
| reim + xyz 点云条件化（scratch） | 0.562/0.559 | reim none 0.553/0.540（+0.9pp/+1.9pp） |
**判定**：
① **reim 的 HAR 增益不可部署**：dev 随机化（子载波偏移 + W(f) 射频响应 + 相位 φ0/SFO/漂移）施加于复数 CSI 后，reim 表示塌至 0.133——接收机相位损伤直接摧毁 reim 的判别结构（训练/测试同在随机化域仍失败 = 信息在随机化下不可用，非训练问题）。与移交文档"ESP32 前端信道估计对相位远比幅度敏感"的警告闭环。
② **条件化在 reim 正表示域仍中性**（+0.9pp/+1.9pp，<3pp 判据）——条件化负结论在第三个表示域（amp/Δ/reim）第三次确认。
**收束**：reim = **诊断域专属增益**（Δ(rt) 域 har 0.553，+10.6pp）；可部署口径（dev）双表示皆负。故事完整形态："Δ(rt)+reim 是诊断域的强协议；可部署化需要接收机损伤鲁棒的相位特征（差分相位等）——留作开放问题"。
（另：两条 ft 臂命令系我设计失误——`har_finetune` 协议必须带 `--pretrained`；"reim ft_none"未定义（无 ckpt 的纯微调 = har_scratch 已跑 0.553）。如需 reim 域迁移测试，正确命令 = `--method har_finetune --pretrained pc_checkpoints/PC_pc_sionna/last.pth`（2500 预训迁移在 reim 域重测）。）

### 13.16b v3 阶段 0a：pplcnt 2p 理论可分上界探针（D88，2026-12-20 训练机执行）

**问题**：chver=4 解析人体信道构造（LOS 阻挡 + 40 点散射 CAL=0.0026 + 多径遮挡）下，1p vs 2p 在理想观测（逐径真值 + 真实人体轨迹 + 精确生产前向）下是否可分？脚本 `probe_2p_separability.py`（非学习式充分统计量，判据预注册于 docstring：最好观测量 AUROC ≥0.90 可分 / ≤0.65 构造性缺失 / 灰区）。

**方法**：30 个 (房间,布局) 实例（同房间 ≥2 个单人生产，真实 body_points 世界系轨迹），按生产前向（body_channel_model + path_occlusion_perturb 逐人逐 RX 叠加）构造 H_A/H_B/H_AB，五观测量 rank-AUROC：阴影深度 LOS / 多径遮挡功率占比 / 显著遮挡径数 / 扰动能量比（饱和统计）/ 被遮挡径顶点空间离散。

**结果**：
| 观测量 | AUROC | d' | 1p 均值 | 2p 均值 |
|:--|:--|:--|:--|:--|
| 阴影深度 LOS | 0.601 | 0.30 | 0.047 | 0.068 |
| 遮挡功率占比 | 0.517 | 0.15 | 0.033 | 0.067 |
| 显著遮挡径数 | 0.517 | 0.24 | 0.27 | **1.10** |
| 扰动能量比（饱和统计） | 0.659 | **0.01** | 57.9 | 59.0 |
| 顶点空间离散 | 0.516 | 0.02 | 0.005 | 0.006 |

**判定：构造性缺失实锤**（全部观测量 AUROC 0.52–0.66，均在 ≤0.65 判定带或贴边；唯一例外"扰动能量比" 0.659 的 d'=0.01——两分布均值重合，0.009 的 AUROC 超额来自方差/尾部差异而非位置平移，不构成判别信号）。
**机理性发现（本探针的核心产出）**：显著遮挡径数 2p 均值是 1p 的 4 倍（1.10 vs 0.27）但 AUROC 仅 0.517——**组内"站位/朝向方差"比"人数增量信号"大约一个数量级**：一个强遮挡位的单人窗，遮挡结构比弱位的双人窗更极端。这从构造层面解释了 CE/序数/CORN/层级四损失族在 2p 上的集体失败（§13.15）：标签增量信号（+1 人）被 placement 方差淹没，且该方差在幅度/相位双表示下均无法被现有模型剥离。
**对 v3 的建议**：① 人体保真度升级（体-体互耦 + 逐体漫散射）**优先级最高确认**——当前构造中两体互耦与漫散干涉确实不存在，探针证明现有可分信号不足；②③④（5GHz/ULA/80MHz）按原计划并行——它们改善精细动态类与角度/时延分辨，与 2p 问题的因果链不同。

### 13.19 v3（chver=5）训练机适配 + 点云条件化重测矩阵（D89，2026-12-21）

**背景**：生成机交付 `sionna_har_dataset_v3`（chver=5：patch_diffuse / 5.5GHz / 4-ant ULA / 80MHz-256SC，四项开关全开；采样矩阵与 v2 逐位一致）。训练机核对：3756 生产 / 23,268 去重窗，窗键与标签同 v2；**生产级划分（seed 3407+17）与 chver4 逐位一致**（train 3201 / test 555 prod）；env 点云 `data/har_env_pc` 400 间覆盖 v3 全部房间；baselines (7,4,256) 793 实例；baselines_fm 10,800（twin 800 = v2 400 间 + 新池 1000 间×10 布局，零相交）。
**矩阵目的（人工明确）**：检验**引入点云条件化能否给下游任务带来增益**——在 v3 升级物理设定下重测 chver4 上为负的条件化结论（D85–D86）；**不做** v3-vs-v2 锚点对照与读取侧单参消融；`scratch_none` 仅作无点云基线。

**读链适配（全部在 XRF55_HAR/，向后兼容）**：
- token 预算与 chver4 锚点一致：`channels = 2×4×256 = 2048`（amp, rx0+rx1）；`patch_c = channels//8 = 256`；`patch_t = 30` → grid (8,10) = **80 CSI tokens**；条件化 +64 scene tokens = 144
- `csi_jepa/sionna_har_v2_data.py`：corpus 增 `ant_mode`(all/ant0)/`sc_mode`(full/mid128)/`cache_dir`/`mat_dir`；从 `rf` 读 `n_subcarriers`/`ula`；`feat_channels()`；共享 `select_and_feat()`（3D/4D 同一入口，v2 逐位不变）；rx01 缓存 mmap；delta `baseline[None]` 广播；`load_window_csi()`
- `sionna_har_v2_downstream.py`：`--ant-mode/--sc-mode`；`hcg` 自动几何（channels=feat_channels，patch_c=channels//8）；stats 缓存 `_ant{n}_sc{m}`（v3 → `_c5`，v2 名不变）；results.json 记 ant_mode/sc_mode
- `build_v3_cache.py`：**v3 rx01 缓存** `sionna_har_dataset_v3/rx01_cache/`（3756 个 `(T,2,4,256)` c64 未压缩 .npy，34.4GB，6 min；与源逐位一致；`_cache_meta.json`）——v3 csi.npz 32MB/生产 0.27s 解压 → 随机 shuffle 下必须缓存；mmap 读 27ms/窗
- 配置：`configs/sionna_har_v3.yaml`（raw）/`_db`（Δ(rt)，本矩阵主口径）/`_dev`（dev）——v3 路径 + cache_dir + num_workers 8
- mat8：`export_har_env_pc_mat.py` 加 `--fc 5.5`（ITU P.2040 四参数式）→ `data/har_env_pc_mat_5g/`（400 间；σ concrete 0.1753 / brick 0.0313 / marble 0.0267 / wood 0.0292 / metal 1e7）
- 冒烟：v2 回归（amp/reim 逐位一致、har_csi 256/32 与旧一致、stats 缓存同名）；v3 各臂形状（full 2048 / ant0 512 / mid128 1024 / ant0+mid128 256）；v3 downstream 2-epoch 五条（none/pc/pcmat8/shuffled/pplcnt）全过；stats 缓存已预建（`har_db_ant4_sc256_c5` / `har_db_mat8_ant4_sc256_c5` / `pplcnt_db_ant4_sc256_c5`）

**批 1 矩阵（v3 点云条件化，db 口径 = Δ(rt)，full 臂，scratch_none 起点；8 条）**
| run | 点云条件化 |
|:--|:--|
| V3HAR_scratch_none | 无（基线）|
| V3HAR_scratch_pc | 3D 环境点云（env_pc xyz，400 间）|
| V3HAR_scratch_pcshuf | 同 pc + eval 场景错配（反捷径）|
| V3HAR_scratch_pcmat8 | 材质感知 8D 点云 @5.5GHz |
| V3PPLCNT_scratch_none / _pc / _pcshuf / _pcmat8 | 同（pplcnt 看 macro）|

**预注册判定**（chver4 锚点：har scratch pc−none = −2.8pp；pplcnt macro +2.0pp；mat8 vs pc = −4.7pp）：
- **主判**：`scratch_pc − scratch_none`（har overall、pplcnt macro）**≥ +3pp 为有效**；<+3pp → 条件化负结论在 v3 仍成立
- **反捷径**：`pcshuf ≪ pc` 才说明模型读点云内容
- **材质升级**：`pcmat8 − pc ≥ +3pp` 才说明材质点云有价值

**结果（2026-12-21，人工执行 8 条）**：

| task | none | pc | pcshuf | pcmat8 |
|:--|:--|:--|:--|:--|
| har（overall / macro） | 0.508 / 0.491 | 0.511 / 0.481 | 0.494 / 0.457 | 0.496 / 0.470 |
| pplcnt（overall / macro） | 0.756 / 0.497 | 0.749 / 0.519 | 0.726 / 0.494 | **0.797 / 0.545** |

逐类（pplcnt，1p 72%）：none 1p 0.91 / 2p 0.40 / 3p 0.33 / 4p 0.35；pc 0.89 / 0.52 / 0.24 / 0.43；**pcmat8 0.95 / 0.40 / 0.32 / 0.52**；pcshuf 0.86 / 0.38 / 0.29 / 0.44。

**判定（预注册兑现）**：
- **主判（xyz 点云条件化）未过**：har pc−none = **+0.3pp**（overall，macro −1.0pp）；pplcnt **macro +2.1pp**（overall −0.7pp）——均 <+3pp → **条件化负结论在 v3（xyz 点云）上仍成立**（与 chver4 一致）。
- **反捷径**：pcshuf−pc = −1.7pp（har）/ −2.3pp（pplcnt）——小幅下降、无坍塌 → 模型对点云内容依赖很弱，与"无增益"自洽。
- **材质升级（mat8）混合信号、未过严判**：har −1.5pp（负）；pplcnt **overall +4.8pp（≥+3pp 过线）/ macro +2.7pp（<+3pp，差 0.3pp 未过线）**；对比 none 为 +4.1pp/+4.8pp。per-class 增益集中在 1p（0.91→0.95）与 4p（0.35→0.52）。train acc 也更高（0.956 vs none 0.938/pc 0.937）。**需复核**：mat8-shuffled 反捷径控制、多种子复现、输入列拆解（材质 6D vs 收发辐射列 I_tx/I_rx）。
- 旁证：v3 绝对水平高于 chver4 锚点（har 0.508 vs 0.447；pplcnt macro 0.497 vs 0.388；**pplcnt 2p 召回 0.40 vs 0.19**——D88 预言的 v3 打开 2p 得到旁证，非本矩阵目的仅记）。

### 13.20 HAR-only 续：v3 域内预训适配 + reim 冒烟（D90，2026-12-21；批 2 待运行）

**背景**：人工指示"先不用考虑 pplcnt，只考虑 har 即可"。HAR scratch 轴（§13.19）已判负（pc−none +0.3pp / macro −1.0pp；mat8 −1.5pp；pcshuf −1.7pp）；HAR 剩余未在 v3 重测的轴 = **预训轴（D85 同款 ft/probe）** 与 **reim 表示（D87：chver4 上 HAR 最大正结果 +10.6pp，db 口径 0.553）**。

**适配（全部 XRF55_HAR/，向后兼容）**：
- `csi_jepa/sionna_har_v2_pc_data.py`：corpus +ant_mode/sc_mode/cache_dir；读 rf→n_sub/ula；`select_and_feat`（3D/4D 同入口）+`read_window`（rx01 mmap 缓存）；`scene_p1` 改 8 频带 over feat channels（v3: 2048/8=256 通道/带）
- `pc_csi_pretrain_v2.py`：corpus 调用加 ant_mode/sc_mode/cache_dir + 打印预训几何
- `configs/pc_jepa_v3har.yaml`：v3 路径 + cache_dir + channels 2048 / patch_c 256 / patch_t 30 → **(8,10)=80 tokens**，与 v3 下游逐位一致（近全量迁移）
- 冒烟：预训 1 epoch（144 tokens = 64 pc + 80 CSI；model 8.37M / predictor 2.15M；~1.4–1.5 s/it → 60 ep ≈ 2h）；HAR reim 在 v3 冒烟通过（channels 4096, patch_c 512 → 80 tokens；`_reim_ant4_sc256_c5` stats 缓存已建）

**修 bug（2026-12-21）**：预训 Dataset `_prod_csi` 的 LRU 驱逐判据写成 `len(cache) > cache_max_bytes`（条数比字节，永不驱逐）——v2 内存数组无后果，v3 换 mmap `.npy` 后每生产留一个 memmap 句柄 → epoch1 第 32 步 `OSError: Too many open files`。修复：mmap 模式不驻留句柄（每次现开；fd 4→4 验证）；非缓存路径改真字节 LRU。冒烟/重跑命令不变（`rm` 无需——PC_v3har 残目录只有 config/csv 表头，重跑同名即可）。

**批 2 命令（HAR-only）**：
1. `PC_v3har` 域内预训（~2h）：`pc_csi_pretrain_v2.py --config configs/pc_jepa_v3har.yaml --run-name PC_v3har`
2. 预训轴 5 条（D85 同款）：ft `{none, pc, shuf}`（ckpt=PC_v3har）+ probe `{pc, none}`（ckpt=PC_pc_sionna）
3. 可选 reim 2 条：`V3HAR_scratch_db_reim`（none）、`V3HAR_scratch_db_reim_pc`

**预注册判据**：条件化（ft_pc − ft_none、probe_pc − probe_none）≥ +3pp；反捷径 ft_shuf ≪ ft_pc；预训红利 ft − scratch（v3 har scratch none 0.508）；reim：v3 reim vs v3 amp 0.508（D87 参考 +10.6pp），reim 域 pc−none。

**结果（2026-12-21，人工执行：PC_v3har 60ep + 5 条下游；scratch_none 锚点 0.508/0.491）**：

| run | overall / macro | 对照 |
|:--|:--|:--|
| PC_v3har 预训 | val ev 0.9975（健康收敛；loss 0.233→0.179） | transfer 339/0（全量迁移 ✓）|
| V3HAR_ft_none | 0.523 / 0.515 | 预训红利 vs scratch_none：**+1.5pp / +2.4pp**（<+3pp，弱正） |
| V3HAR_ft_pc | 0.523 / 0.487 | **ft_pc − ft_none = 0.0pp / −2.8pp** → 条件化无增益 |
| V3HAR_ft_shuf | 0.532 / 0.510 | **ft_shuf > ft_pc（+0.9pp）** → 反捷径未过（无内容读取）|
| V3HAR_probe_pc | 0.311 / 0.265 | probe 口径（PC_pc_sionna，transfer 324/15） |
| V3HAR_probe_none | 0.331 / 0.285 | **probe_pc − probe_none = −2.1pp / −2.0pp** → 负 |

**判定（HAR-only · v3 三轴齐备）**：
- **预训红利**：ft_none − scratch_none = +1.5pp / +2.4pp（弱正、未达 +3pp）——PC_v3har 域内预训略有帮助（chver4 上同口径为 0.309 vs 0.447 = 负）；
- **条件化**：三轴全部零到负——scratch pc−none +0.3pp / −1.0pp（§13.19）；**ft pc−none 0.0pp / −2.8pp**；**probe pc−none −2.1pp / −2.0pp**；
- **反捷径**：scratch shuf −1.7pp、ft shuf +0.9pp（>pc）→ 均无点云内容读取迹象；
- 结论：**"引入点云条件化给 HAR 带来增益"在 v3 上不成立**（三轴与 chver4 一致，负结论再次确认）。
**HAR-only 待办**：可选 reim 2 条（`V3HAR_scratch_db_reim` / `_reim_pc`：chver4 reim 是 HAR 最大正结果 +10.6pp，v3 上尚未测）——是否跑由用户定；若 reim 在 v3 也有利，可再看 reim 域条件化。

### 13.21 HAR α-1+2+3：读侧全 RX / 读出头池化 / 训练配方+增强（D91，2026-12-21/22；六条结果 + α-combo 交付）

**动机**：v3 HAR 卡在 ~0.50 且严重过拟合（`V3HAR_scratch_none` train acc 0.89–0.96 vs test 0.508/0.491；ft 0.523/0.515）。点云条件化三轴已判负（§13.19–13.20），转查网络/训练侧被忽视的限制：
- **α-1 读侧全 RX**：v3 每帧 7 RX，此前只读 rx0+rx1（丢 5/7）。扩 `n_rx_used`（4 / 7）→ channels 4096 / 7168；`grid_c` 16 / 28 保持 patch_c=256 → grid (16,10)=160 / (28,10)=280 CSI tokens（+64 pc = 224 / 344 tokens）。rx07 派生缓存 3756 生产 `(T,7,4,256)` c64 = 120.6GB `/mnt`（`sionna_har_dataset_v3/rx07_cache/`，`build_v3_cache.py --rx 7`，与源逐位一致校验）。
- **α-2 读出头**：`ClsHead` 增 `attn`（可学习 query 注意力池）与 `cls`（序列首 learnable [CLS] token 读出，`PCSIJEPA.use_cls`）；对照旧 `mean`。
- **α-3 训练配方 + 增强**：recipe = lr 1e-3（原 1e-4）/ wd 0.05（原 0.01）/ 50 ep（原 20）/ cosine + warmup 3 / grad_clip 1.0 / label_smoothing 0.1；recipe_aug = recipe + dropout 0.1 + `data.augment`（time_roll ±10 frames / sub_shift ±0.5 bin / gain_db ±1 dB per-(rx,ant) / awgn SNR 20–40 dB / freq_mask ≤2×16 SC / time_mask ≤1×15 frames，仅 train loader）。增强在复数 CSI 窗上施加后再 `select_and_feat`（Δ 特征口径下与基线一致）。

**六条命令（XRF55_HAR/ 下；2 卡并行；均以 `V3HAR_scratch_none` 0.508/0.491 为锚点）**：
1. `V3HAR_scratch_db_rx4`：`--task har --method har_scratch --config configs/sionna_har_v3_db_rx4.yaml --run-name V3HAR_scratch_db_rx4`（估 ~40–60 min）
2. `V3HAR_scratch_db_rx7`：同上 `configs/sionna_har_v3_db_rx7.yaml`（估 ~1.5–2.5 h）
3. `V3HAR_scratch_db_attn`：`configs/sionna_har_v3_db.yaml` + `--head-pool attn`（~25 min）
4. `V3HAR_scratch_db_cls`：`configs/sionna_har_v3_db.yaml` + `--head-pool cls`（~25 min）
5. `V3HAR_scratch_db_recipe`：`configs/sionna_har_v3_db_recipe.yaml`（~55–70 min）
6. `V3HAR_scratch_db_recipe_aug`：`configs/sionna_har_v3_db_recipe_aug.yaml`（~70–90 min）

注：configs 默认 `scene_mode: pc`（沿用 v3_db 模板；v3 三轴条件化≈0）；若要看纯无点云对照，追加 `--scene-mode none`（与锚点同 scene 口径）。

**预注册判据**：单轴主判 = 相对 `V3HAR_scratch_none`（har overall 0.508 / macro 0.491）**≥ +3pp** 为有效；观察 train-test gap 是否收窄（过拟合假说检验）；各轴单种子（首轮筛选），有效后再多 seed 复验。

**结果（2026-12-22，人工执行六条 + §13.20 待办两条 reim；锚点 `V3HAR_scratch_none` 0.508/0.491）**：

| run | overall / macro | Δ vs none | train acc(末) | 耗时 |
|:--|:--|:--|:--|:--|
| `rx4`（α-1） | **0.640 / 0.625** | **+13.2 / +13.4pp** | 0.896 | 68.5 min |
| `rx7`（α-1） | **0.711 / 0.697** | **+20.4 / +20.6pp** | 0.930 | 112 min |
| `attn`（α-2） | 0.538 / 0.509 | +3.0 / +1.8pp | 0.847 | 26.3 min |
| `cls`（α-2） | 0.461 / 0.445 | −4.7 / −4.6pp | 0.869 | 26.5 min |
| `recipe`（α-3a） | 0.569 / 0.540 | +6.2 / +4.9pp | 0.728 | 64.5 min |
| `recipe_aug`（α-3b） | 0.594 / 0.557 | +8.6 / +6.6pp | 0.601 | 251.6 min |
| `reim`（none） | 0.436 / 0.411 | −7.2 / −8.0pp | 0.997 | 45.4 min |
| `reim_pc` | 0.470 / 0.445 | −3.8 / −4.6pp | 0.972 | 49.2 min |

**判定**：
- **α-1 全 RX 是决定性正轴**（唯一大幅过 +3pp 线）：rx4 +13.2pp、rx7 +20.4pp，overall/macro 双线；per-class 全面上升（rx7：stand_idle 0.919、jog 0.868、type_keyboard 0.853、wave 0.797；仍弱：walk 0.446、fall 0.512、sit_down 0.603）。train acc 0.896/0.930 → 过拟合仍重，有正则空间。
- **α-3 训练配方有效**：recipe +6.2pp / recipe_aug +8.6pp（0.594）；train acc 0.892→0.728/0.601（增强 batch 口径），过拟合大幅缓解。
- **α-2 读出头**：attn +3.0pp overall / +1.8pp macro（overall 过线、macro 未过）+3pp；cls −4.7pp（负）。仅 attn 保留为候选。
- **reim 在 v3 翻转**：chver4 +10.6pp（0.553）→ v3 上 0.436（none）/0.470（pc），均低于 amp 0.508；reim train acc 0.997（严重记忆）。v3 的 80MHz/patch_diffuse 升级后 amp 已足够、reim 无优势。
- **reim 域内条件化正信号（仅记、待复核）**：reim_pc − reim_none = +3.4pp / +3.4pp（过 +3pp 线）——单 seed、无 shuffled 反捷径、且绝对水平低于 amp，不改变 amp 域条件化负结论。
- 耗时：recipe_aug 251.6 min（增强 CPU 主导：原实现 complex64×float64 权重/噪声 → complex128 提升）；已优化 `augment_window` 全程 complex64 + `getitem` 先切所选 RX + Generator float32 噪声（2RX 32ms / 4RX 60ms / 7RX 122ms，~3.7× 加速；sub_shift maxerr ~2.5e-7、delta-slice 逐位一致）。

**α-combo 批（下一批，2026-12-22 交付；组合已证正轴 rx7 × recipe/recipe_aug × attn）**：
1. `V3HAR_scratch_db_rx7_recipe`：`configs/sionna_har_v3_db_rx7_recipe.yaml`（7RX + α-3a 50ep；~4.7h）
2. `V3HAR_scratch_db_rx7_recipe_aug`：`configs/sionna_har_v3_db_rx7_recipe_aug.yaml`（7RX + α-3b；12 worker 增强与 GPU 重叠；~5h，flagship）
3. `V3HAR_scratch_db_rx4_recipe_aug`：`configs/sionna_har_v3_db_rx4_recipe_aug.yaml`（4RX + α-3b；~3h）
4. `V3HAR_scratch_db_rx7_recipe_aug_attn`：`configs/sionna_har_v3_db_rx7_recipe_aug_attn.yaml`（7RX + α-3b + attn；~5h）

全部冒烟通过（2 ep × 2 batch，产物已清）。预期：rx7 + recipe/recipe_aug 有望 0.75–0.80；四轴进一步看 attn 是否叠加、以及 4RX 下增强是否缩小与 7RX 的差距。

**α-combo 结果（2026-12-23，人工执行；锚点 none 0.508/0.491）**：

| run | overall / macro | 对照 | train acc(末) | 耗时 |
|:--|:--|:--|:--|:--|
| `rx7_recipe` | 0.741 / 0.717 | vs rx7 +3.0/+2.0pp | 0.999（严重记忆） | 200 min |
| `rx7_recipe_aug` | **0.800 / 0.778** | vs none **+29.2/+28.7pp**；vs rx7 +8.8/+8.1pp；vs rx7_recipe +5.9/+6.1pp | 0.826 | 590 min* |
| `rx7_recipe_aug_attn` | 0.796 / 0.774 | vs rx7_recipe_aug −0.3/−0.5pp（attn 不叠加） | 0.813 | 423 min |
| `rx4_recipe_aug` | 0.730 / 0.691 | vs rx4 +9.0/+6.6pp；vs rx7_recipe_aug −7.0/−8.7pp | 0.715 | 375 min* |

\* 两条 aug 跑时段重叠（CPU 增强争用），单独跑的 attn 423 min；增强 CPU 开销仍 ~3.7h/50ep。

**判定（2026-12-23）**：
- **HAR 最好结果 0.800 / 0.778**（rx7 + recipe_aug + mean-pool + pc，单 seed）——较 v3 起点 0.508 提升 **+29.2pp**；较 chver4 锚点 0.447 提升 +35.3pp。
- **rx7_recipe（无增强）train acc 0.999 / test 0.741**：高 lr + 长训练在 7RX 上完全记忆训练集 → 增强/正则对 7RX 是必需项（aug 再 +5.9pp，train acc 0.826）。
- **attn 在强骨干上不叠加**（−0.3pp，噪声内）→ 读出头保持 mean-pool。
- **rx4_recipe_aug 0.730 vs rx7_recipe_aug 0.800**：增强把 4RX 从 0.640 提到 0.730（+9.0pp），但 7RX 仍领先 7.0pp → RX 数是主因，正则不能替代。
- 剩余弱类（rx7_recipe_aug）：walk 0.643、sit_down 0.643、fall 0.548、bend_pickup 0.659；小类 sit_down(126)/fall(84) 仍难。
- **未决问题**：① 点云在强骨干（0.80）下是否仍无增益（需 `--scene-mode none` 对照 + 可选 shuffled 反捷径）；② 50ep cosine 末尾 train acc 仍 0.826/loss 降 → 延长训练或调容量/增强强度是否有空间；③ 单 seed 复现（±1pp 级）。

**已保存 ckpt 复评（`eval_v3_ckpt.py`，2026-12-23；不动训练）**：
- **TTA（时间轴 roll 集成，幅度特征上 torch.roll = 先 roll 复数窗再取幅度，等价）**：`V3HAR_scratch_db_rx7_recipe_aug` base 0.800/0.778 → rolls [0,±5,±10,±15,±20] 9 视角 softmax 平均 **0.836 / 0.813**（**+3.6pp / +3.6pp**）；3 视角 [0,±10] 0.834；单视角 0.790–0.805（无单视角优于 base 明显；增益来自多视角平滑）。per-class：walk_slow +6.1pp、wave +5.6pp、bend_pickup +5.6pp、sit_down +4.0pp、stand_idle −1.2pp。`rx7_recipe_aug_attn` TTA 0.830/0.804；`rx7_recipe` TTA 0.789/0.763。
- **场景错配探针（eval 批内 perm，3 次）**：`rx7_recipe_aug` 0.771 / 0.781 / 0.787（macro 0.748/0.760/0.763）vs base 0.800/0.778 → 平均 **−2.0pp / −2.1pp**：强骨干下模型部分读取场景 token 内容（但幅度远小于早期反捷径坍塌；且 pc-vs-none 训练对照在 rx2 上 ≈0，强骨干 none 对照待跑）。
- 多 ckpt TTA 集成：aug+attn 0.839/0.813、三 ckpt 0.843/0.818 —— 相对单 ckpt TTA 仅 +0.2~0.7pp，不划算。

**下一批（已交付，2026-12-23；配置已冒烟）**：
1. `V3HAR_scratch_db_rx7_recipe_aug_none`：`configs/sionna_har_v3_db_rx7_recipe_aug_none.yaml`（与 0.800 版完全同配方，仅 scene_mode=none）→ 强骨干点云净效应（预计 ~7h）。
2. `V3HAR_scratch_db_rx7_recipe_aug_e80`：`configs/sionna_har_v3_db_rx7_recipe_aug_e80.yaml`（50→80 ep，cosine 全程）→ 延长训练探容量/欠拟合（预计 ~11h）。
3. 任意 ckpt 复评/TTA：`python eval_v3_ckpt.py --run-dir har_eval_results/<run> --tta-rolls 0,5,-5,10,-10,15,-15,20,-20`。

### 13.22 主口径切换：窗 CSI（raw）替代 Δ 基线（D92，2026-12-23）

**人工指示**：「我们不能永远以Δ信号（csi_Δ = 窗 CSI − 基线）作为网络输入。我们应该以直接使用加完后的信号（窗 CSI ）为主。」

**现状**：v3 至今全部下游 run 均为 `delta_baseline=true`（Δ(rt) 诊断口径）；chver4 上 raw scratch 0.139 vs Δ 0.589（§13.9）。转换到 raw 主口径需在 v3 物理升级 + rx7 + recipe_aug 下重建基线，并验证增强/点云/rx 轴在 raw 下是否仍成立。

**新增 raw 配置（`delta_baseline: false`，其余与对应 Δ 版逐项一致）**：
- `configs/sionna_har_v3_raw_rx7_recipe_aug.yaml`（raw 主旗舰：rx7 + recipe_aug + pc，50ep；对应 Δ 版 0.800/0.778）
- `configs/sionna_har_v3_raw_rx7_recipe.yaml`（raw + recipe 无增强；隔离增强作用；对应 Δ 版 0.741/0.717）
- `configs/sionna_har_v3_raw_rx7_recipe_aug_none.yaml`（raw + recipe_aug + scene_mode none；raw 域点云对照）
- raw rx7 的 channel_std 统计量缓存为 `data/sionna_har_v2_stats_har_ant4_sc256_rx7_c5.npz`（无 `_db` 后缀，首次运行生成）
- 原 Δ 待办（`V3HAR_scratch_db_rx7_recipe_aug_none` / `_e80`）暂降为备选参考。B 计划（若 raw 明显落后）：`input_mode: detrend`（仅用窗内信息、无需空室基线）可作无基线替代口径另测。

**raw 主口径结果（2026-12-23，人工执行三条）**：

| run | overall / macro | 对照 | train acc(末) | 耗时 |
|:--|:--|:--|:--|:--|
| `raw_rx7_recipe_aug`（pc） | **0.707 / 0.670** | vs Δ 版 0.800/0.778 = **−9.3 / −10.8pp**；vs old raw 0.139 = +56.8pp | 0.739 | 556 min* |
| `raw_rx7_recipe`（无 aug） | 0.671 / 0.641 | vs raw_aug −3.6/−2.9pp | 0.999（记忆） | 190 min |
| `raw_rx7_recipe_aug_none`（无点云） | 0.656 / 0.607 | **pc − none = +5.1pp / +6.3pp**（过 +3pp 线） | 0.671 | 392 min* |

\* 三条 aug 同时跑争 CPU（各 12 worker），单独时间应更短。

**判定（2026-12-23）**：
- **raw 主口径建立：0.707 / 0.670**（rx7 + recipe_aug + pc）；相对 Δ 口径损失 −9.3pp，但远高于 chver4 raw 0.139（v3 升级 + rx7 + 配方让 raw 从不可读变为 70.7%）。差距主要在小/瞬态类：sit_down 0.357 vs Δ 0.643、stand_up 0.587 vs 0.790、fall 0.345 vs 0.548、type_keyboard 0.752 vs 0.902；静态类 stand_idle 0.996 反超 Δ 0.985。
- raw 训练曲线末段仍升（epoch 40→50 train 0.718→0.739、loss 1.07→1.03）且 train−test gap 仅 3pp（0.739 vs 0.707）→ **raw 欠拟合/未训满**，延长训练（e80）有空间；无增强 raw overfit 到 train 0.999（test 0.671）→ 增强仍是必需。
- **raw 域出现条件化正信号（重要、待复核）**：`raw_rx7_recipe_aug`（pc）0.707/0.670 vs `raw_rx7_recipe_aug_none` 0.656/0.607 → **pc−none = +5.1pp overall / +6.3pp macro**（首次有训练对照过 +3pp 判据）；增益集中在小/瞬态类（fall +20.2pp、bend +12.1、sit_down +11.1、stand_up +11.0、stand_idle +3.1；walk/jog/wave 仅 ~+1pp）。解释假说：raw CSI 的静态多径由房间几何主导，点云为网络提供场景几何上下文以解释/分离合信号（Δ 域已显式去掉静态背景，故 pc 无增益）。**复核缺口**：单 seed、无场景错配反捷径（本机 GPU 被他人占用，`eval_v3_ckpt.py --n-perm-rep` 待跑）、无 onehot 对照（区分几何内容 vs 额外容量/房间先验；注意生产级划分使 263/264 test 房间也在 train 出现，但 pc 为连续几何编码、无 id 查表）。

**已保存 ckpt 复评（raw pc，2026-12-23，人工执行）**：
- TTA（rolls 0,±5,±10,±15,±20）：0.707/0.670 → **0.732 / 0.696**（+2.5/+2.6pp，弱于 Δ 版 +3.6pp）。
- **场景错配 3 次：0.7048/0.6678、0.7061/0.6698、0.7028/0.6671 vs base 0.7069/0.6700 → 平均 −0.2pp，几乎无下降** ⇒ raw pc 模型推理期**不读取**房间特定场景 token 内容（与 Δ 版 ckpt −2.0pp 不同）。

**关键方法学发现（同日复核）：pc vs none 此前并非 seed 对齐对照！**
- `PCSIJEPA.__init__` 中 pc/onehot 场景支路建参消耗全局 torch RNG，而 `torch.manual_seed` 只在 main 开头调用一次 → 同 seed 下 pc 与 none 的共享 blocks/mask_token/head 初始化权重不同，且后续 DataLoader shuffle 与增强 worker seed 也因全局 RNG 状态漂移而不同（实测同 seed：blocks.0.attn.in_proj_weight maxdiff 0.153、mask_token 0.079）。故 raw 的 pc−none +5.1pp 目前**无法排除初始化/数据序随机差异**（尤其与场景错配零下降合起来看，pc 增益可能是训练期额外 token/优化效应或 seed 波动，而非点云几何内容读取）。
- **修正（D92b，已改代码）**：① `csi_jepa/pointcloud.py` 场景支路参数初始化前后保存/恢复 CPU RNG state → pc/onehot/none 共享模块初始化完全一致（实测 all shared keys equal、head equal，场景支路自身仍随机）；② `sionna_har_v2_downstream.py` train_loader 使用独立 `torch.Generator`（seed+1234）驱动 shuffle 与 worker seed → 数据序/增强随机序不再受模型前向 RNG 消耗影响。
- **待办**：用修正后代码重跑 seed 对齐的 raw pc / none 对照（50ep 两条）以定条件化归属；raw e80 延长训练（配置已备好）；GPU 目前被他人占用暂未冒烟/运行。

**seed 对齐复核结果（2026-12-24，人工执行对齐 A/B；e80 在跑）**：

| run | overall / macro | 对照 |
|:--|:--|:--|
| `raw_rx7_recipe_aug_aligned`（pc，对齐初始化） | 0.680 / 0.640 | 旧 pc 0.707/0.670 → **−2.7pp** |
| `raw_rx7_recipe_aug_none_aligned`（none，对齐初始化） | 0.677 / 0.629 | 旧 none 0.656/0.607 → **+2.1pp** |
| **对齐 pc − none** | **+0.25pp / +1.18pp** | 旧对比 +5.1/+6.3pp（假象） |

- **修正结论**：先前的 raw 域 +5.1pp/+6.3pp 条件化正信号**基本是初始化/数据序混淆造成的**（旧 pc 偏高 2.7pp、旧 none 偏低 2.1pp）；seed 对齐后 pc−none = +0.25pp overall / +1.18pp macro（未过 +3pp 判据，macro 亦不显著）→ **点云条件化在 raw 域同样无实质增益**，与 Δ 域三轴（scratch/ft/probe）结论一致。per-class 差异正负互见（fall +11.9、bend +3.8、wave +2.2、stand_idle +1.9；jog −4.3、type_keyboard −3.8、walk −0.4、walk_slow −0.3），无系统性方向 → 与"零效应"自洽。
- **方法学教训**：单 seed 初始化/数据序漂移可造成 ±2–3pp 级差异，足以把零效应显示成 +5pp；单 seed 下 <3pp 的 pc−none 差异不可当证据。对齐修复（D92b）后仍建议多 seed（独立 train_seed，split 不变）再确认小效应。
- 对齐后 raw pc 50ep 为 0.680/0.640（旧 0.707 是未对齐 init 的较优种子实例）；`raw_rx7_recipe_aug_e80` 正在跑（已见 57/80 epoch，train acc 0.673、loss 1.153；cosine 80ep 中段 lr 仍高，末尾退火后再看）。

### 13.23 定位任务快速试验（D93，2026-12-24；导师建议：去那些论文的任务上看点云有无增益）

**决策背景**：导师建议把当前模型放到"环境信息论文擅长的任务"（如定位：WiFo-M² 无线定位、JEPA-MSAC 定位、WWM 定位等）上试，看引入点云能否带来增益（而非只在 HAR/感知任务上反复）。本机无 WiFo-M² / DeepSense / WWM 外部数据集，采用同任务族的现有 **sionna 2500 场景射线追踪定位**（CSI + 3D 点云 env_pc → UE 轨迹 XY 回归；与 WWM/ChannelFM-GT 的点云+信道设定同构，Phase PC 已建管线）。旧 Phase PC 结果（全量 2500 场景、旧 mirror 配方）：probe pc 3.86 vs none 4.09 vs onehot 4.02；ft pc 1.19 vs onehot 1.14 vs scratch 1.79（**缺 ft none**；且为 RNG 对齐修复之前）。

**快速试验设计（D93）**：
- 子集 `max_scenes=1000`（前 1000 个 scene；train 432k / test 48k 快照，interp 逐场景 90/10；旧全量 1.08M/120k 的 40%，时间 ~40%）；
- 当前配方：PCSIJEPA dim256 depth8 dropout 0.1；`fp_scratch` 从随机初始化训练；AdamW lr 1e-3 / wd 0.05 / cosine + warmup 2 / grad_clip 1.0 / SmoothL1 β=1m / 20 epochs；input channel_std 统计缓存 `data/sionna_loc_stats_2x256_s1000.npz`（mean≈0，std≈1.36e-3，train 200 场景子样；三臂共用）；
- 公平性：沿用 D92b 的 PCSIJEPA RNG 隔离 + `pc_csi_downstream_fp.py` train_loader 独立 `torch.Generator`（seed+1234）→ pc/none/onehot 共享 blocks/head 同初始化、同数据序；
- 三臂（同 config，仅 `--scene-mode` 不同）：`pc`（64 点云 patch tokens）/ `none`（无场景）/ `onehot`（场景 id 嵌入 + 位置编码，反查表对照）。
- 判据（预注册）：mean 误差 pc < none 且 pc < onehot（至少相对 none 降 ≥10%）→ 点云在定位任务上有增益；pc ≈ none 或 onehot ≤ pc → 定位上仍无增益（随后可补 shuffled 错配探针）。另可补旧矩阵缺失 `PC_ft_none_sionna`（现有 `PC_none_sionna` ckpt + mirror 配方，~1–1.5h）。

**实现**：`pc_csi_downstream_fp.py` 增 `--max-scenes` / config 同名键（传 PCSceneCorpus.max_scenes）；`--scene-mode` 对 fp_scratch 亦生效；可选 `data.use_channel_stats` 缓存计算与注入；`grad_clip` 配置；train_loader 独立 generator。新配置 `configs/pc_eval_fp_fast_loc.yaml`。三条 2-batch 冒烟（pc/none/onehot）通过、产物已清；`sionna_loc_stats_2x256_s1000.npz` 已生成。**命令与预计时间**：`LOC_fast_{pc,none,onehot}` 三条（`fp_scratch --config configs/pc_eval_fp_fast_loc.yaml --scene-mode ...`；pc/onehot ~1–2h、none 更快；三卡并行或顺序约 2–4h）。

**D93 结果（2026-12-24，人工执行三臂；终版）**：

| run | mean error (m) | median (m) | p75 (m) | p90 (m) | %<1m | 耗时 |
|:--|:--|:--|:--|:--|:--|:--|
| `LOC_fast_pc` | **1.189** | **0.969** | 1.485 | 2.309 | **52.1%** | 134 min |
| `LOC_fast_onehot` | 1.284 | 1.065 | 1.599 | 2.550 | 45.8% | ~140 min |
| `LOC_fast_none` | 4.092 | 4.014 | 5.237 | 6.602 | 3.4% | 54 min |

**判定（D93）**：
- **相对无环境条件化，点云/场景条件化带来巨大增益**：pc vs none：mean 1.189 vs 4.092（**−70.9%**）、median 0.969 vs 4.014（−75.9%）、%<1m 52.1% vs 3.4%（+48.7pp）。`LOC_fast_pc` 与旧全量 pretrain+ft 的 `PC_ft_sionna`（1.191m/0.975m/51.6%）几乎逐位一致——1000 场景子集 + 从零 + 现行配方 20ep 复现同一水平。
- **pc 优于 onehot（点云几何内容有正向增量）**：mean 1.189 vs 1.284（**−0.094m = −7.3%**）、median −9.0%、%<1m +6.2pp；逐场景配对：pc 更优 667/1000 场景，配对均差 0.094±0.008m（scene-level SE，t=11.6，bootstrap 95% CI [0.078, 0.110]）。注意 onehot 仍含 point-cloud patch 中心的 POS 编码（pos_mlp(center_norm)），所以这 0.094m 是"点云 patch 内容几何"超出"场景 id + 粗位置"的净增量。
- **反捷径（eval 期 scene token 批内错配，复用 LOC_fast_pc ckpt）**：base 1.189m → perm 5.047m / 5.034m（median 4.83，%<1m 7%）——比 none 4.09 还差 → 模型强烈依赖正确的场景几何/身份映射（错配把房间坐标对错位），tokens 被真实消费。
- **none 不是优化 bug，是任务结构**：none train loss epoch1 2.148→epoch20 2.058 停滞（预测近似全局均值，pred std 0.48/0.25 vs 标签 std 2.99/3.94）；诊断（200 场景 3ep 仍 4.11m；MLP 回归原始 CSI 512 维 20ep 亦 train 3.85m/test 4.12m）→ 单快照 CSI（7.68MHz/SNR20）在 1000 房间上无场景信息时无法定位绝对 XY；场景条件是定位可学的前提。
- **判读与缺口**：在定位任务上"引入环境信息"是有增益的（相对 none 巨大；相对 id+粗位置 pc 仍有 ~7% 误差降幅）——与 HAR 上的零增益形成对照，符合导师"到环境信息论文的任务上试"的动机。**缺口**：单 seed；1000 场景子集；interp 划分（训练/测试同场景轨迹连续块）；旧全量 mirror 配方曾得 onehot 1.136 < pc 1.191（与本次 pc<onehot 相反），说明 ~0.1m 级别的 pc−onehot 差异需要多种子/全量复核；pc 的增益幅度也可能部分来自场景几何/布局对每房间轨迹坐标映射的提示（但 perm 探针表明它确实读场景 token）。若时间允许：补多种子（如 `--train-seed`）或全量 2500 + 当前配方复核 pc vs onehot；及 loso 留出场景（onehot 结构性失效、pc 可用几何）作进一步区分。
- **补充旁证（同日）**：`V3HAR_raw_rx7_recipe_aug_e80` 0.6806 / 0.6431 vs aligned 50ep 0.6798 / 0.6403 → +0.1 / +0.3pp；raw 主口径 50→80ep 无实质提升（收敛/平台）。

### 13.24 loc_v3 定位（普通/材质点云）+ ChannelFM-GT 机制纠偏 + HAR 机制仿照实验组（D94，2026-12-24）

**触发**：生成机交付 `sionna_loc_dataset_v3`（1000 场景 × 480 快照，5.5GHz / 80MHz / 256SC / UE 4 元 ULA / chver=5 / 空室无人体；18GB，已同步 `/mnt`）。人工要求：① 在 loc_v3 上试点云（含 ChannelFM-GT 式丰富材质点云）是否有效；② 反思此前对 ChannelFM-GT 等 SOTA 的仿照/复现程度是否不够，在**当前 HAR 感知模型**基础上加"别的组"机制实验；**中心仍是感知任务而非定位任务**。

**ChannelFM-GT 论文核对（关键纠偏，arXiv 2612.12853 原文 Eqs.1–4）**：
- 富环境输入是 **6D 材质感知点云** $\tilde p_i=(x,y,z,\sigma,\epsilon,t)$（σ/ε/t 为材料电磁参数），**不是 8D 点云**；
- 另有**独立坐标辐射图** $G_2=[G_{TX};G_{RX}]\in\mathbb R^{2\times L_c\times L_r}$：把 Tx/Rx 平面位置落到 2D 网格，在半径 $R_n$ 圆内填节点高度 $z_p$、其余为 0，由**独立坐标图编码器 + cross-modal Transformer 融合**处理；
- 我们此前的 `mat8` 是把材质 6D 点云和 I_tx/I_rx 两个指示列硬拼为 8D 点列，**没有实现坐标辐射图编码器，也没实现跨模态融合**（仍是单 transformer 同序 token concat）→ 人工"仿照深度不够"的怀疑在机制层面成立（这是后续 HAR 组实验的动机）。
- 对**定位**任务：Rx（UE）坐标=回归标签，$G_{RX}$/I_rx 不可作为输入（否则泄漏）；loc_v3 的 rich pc 做 **mat6 = 6D 材质点云**，及 **mat7 = mat6 + I_tx**（Tx 坐标由 run.json 已知）；不再伪称 8D（若要 8D 张量只能给 I_rx 置零，信息=mat7）。

**loc_v3 数据接入与设计**：
- 沿用 `pc_data.py`/`pc_csi_downstream_fp.py`，改动：`_csi_rows` 读 v3 `estimated_csi (4,480,4,256)` → rows `(T,8,256)` ant-major `[a0re,a0im,...]`；配置 `csi_channels=8, csi_patch_c=2, csi_patch_t=32` → grid (4,8)=**32 CSI tokens**（+64 场景 tokens）；`PCSceneCorpus` 增 `exclude_scenes`（剔除全零径 scene_29）、`env_mat_dir/env_mat_mode`（mat6/mat7）；新增 `split='scene'` **场景级不重叠划分**（遵循 loc_v3 报告 §5.11：同场景 480 快照为连续轨迹，按 scene id 划分防泄漏）。loc_v3 三臂 config 用 800/200 scene split（训练 scene 0–799 除 29 =799 场景 383,520 快照 / 测试 scene 800–999 =200 场景 96,000 快照），SNR20 estimated_csi，当前配方（dropout 0.1 / lr1e-3 / cosine+warmup2 / wd0.05 / clip1 / 20ep，batch 256 以适配共享 GPU 显存）；channel_std 缓存 `data/loc_v3_stats_8x256_scene800.npz`。
- 材质点云：新 `export_loc_v3_env_pc_mat.py`（复用 sionna_gen 全局面积加权采样 + FPS 逻辑，**附加材质但点集与 env_pc.npz xyz_fps 逐位对齐**，验证 scene_0/1 全等；ITU P.2040 @5.5GHz σ/ε；t=0.1m；不含房顶）→ `data/loc_v3_env_pc_mat_5g/scene_<id>.npz` `{xyz_mat_fps (2048,6), i_tx (2048,), tx_xyz}`；后台导出中（~400+/1000）。
- 配置：`configs/loc_v3_eval_{pc,mat6,mat7}.yaml`；冒烟 pc/mat6/mat7 通过（batch128 on GPU1，产物已清；batch256 配置因共享卡显存）。**臂**：`LOCv3_none`（config pc + `--scene-mode none`）/ `LOCv3_pc` / `LOCv3_mat6` / `LOCv3_mat7` / 可选 `LOCv3_onehot`（config pc + `--scene-mode onehot`；**scene split 下 test scenes 未见于 train，onehot 结构性失效，是反查表对照**）。注意：旧 `LOC_fast_*` 是 interp 同场景轨迹划分（D93），loc_v3 主口径改为 scene-disjoint，不可直接跨数据集比数。

**HAR 感知机制仿照实验组（中心任务，raw 主口径 rx7 + recipe_aug；pc baseline aligned 0.680/0.640，旧非对齐 0.707 作参考）**：
- **C1 · 忠实材质点云 + 对齐点集**：新 `data/har_env_pc_mat_5g_aligned/`（loc 导出器 `--task har_v3` 400 房间；修复旧 mat 导出含房顶/点集与 env_pc 不一致的混淆）；`sionna_har_v2_data.py` 增 `env_source='mat6'`（6D，room 级）/`mat8`（6D+I_tx+I_rx，布局级）；配置 `sionna_har_v3_raw_rx7_recipe_aug_{mat6,mat8}.yaml`（data.env_source + mat_dir aligned）。→ `V3HAR_raw_rx7_recipe_aug_mat6` / `_mat8`，检验 ChannelFM-GT 式材质信息在感知任务上的净效应。
- **C2 · 跨模态融合机制（ChannelFM-GT cross-modal 轻量仿照）**：`PCSIJEPA` 增 `scene_fusion ∈ {concat, film, cross}`：`film`=场景池化→(γ,β) 调制 CSI tokens；`cross`=CSI tokens 经 blocks 后 cross-attention 读取 scene tokens（分模态编码+跨模态融合）；融合模块初始化同样 RNG 隔离（同 seed 下 concat/film/cross 共享 blocks/head 权重 equal 已单测；forward 344/280/280 tokens 正常）。配置 `..._film.yaml`/`..._cross.yaml`。动机：raw pc ckpt 的 eval scene-perm 无下降（模型在 concat 下几乎不读 scene tokens）→ 融合瓶颈假说；若 film/cross 出现增益且 perm 下降，则"复现不够"在融合层面获证。→ `V3HAR_raw_rx7_recipe_aug_film` / `_cross`。
- **C3 · 坐标辐射图编码器（下一步实现，忠实 Eq.1–2）**：从 baselines 的 tx (3,)/rx (7,3) 按房间 bbox 生成 2D 坐标辐射图（TX + 7 RX 多通道或 2 通道），独立 CNN 编码为 tokens 经 cross-attention 融合；HAR 有 Tx/Rx 坐标可完整复现，loc_v3 只能 Tx 单通道。
- **C4 · WiFo-M² ContraSoM 式场景↔CSI 对齐（待排）**：预训练/训练侧加 scene-CSI 对比对齐辅助损失（或 frozen encoder + adapter）；**C5 · WWM MMoE 专家路由融合（备选）**；JEPA-MSAC 的时序块掩码已在 v3 预训（rect_c=2,rect_t=3 + link_dropout 0.3）实现。
- 当前 GPU 被他人作业占满（3 卡 97–100%），冒烟借用共享卡完成；loc_v3 全量实验与 HAR 机制组待卡空后跑。

**D94b 两个真问题核实与修复（2026-12-24，人工质询后）**：
1. **材质列量纲爆炸（确认）**：loc_v3 train 799 场景中 **229 场景含 metal**（σ=1e7）；HAR aligned 400 间中 **131 间含 metal**；`PointPatchTokenizer` 直接把 `patches[...,3:]` 原始值送 `nn.Linear` → 1e7 主导激活/梯度。修复：`csi_jepa/pointcloud.py` 新增 `apply_mat_norm(pts, mean, std)`——col3 σ 先 `log10(max(σ,1e-12))`，cols[3:] 按**训练集**逐列 mean/std z-score 并截断 ±4（防金属极端值）；训练集统计缓存：`data/loc_v3_env_pc_mat_stats.npz`（loc_v3 train 799 场景×2048 点：logσ mean −1.188/std 0.620，ε 4.877/1.174，t 0.1/1，i_tx 0.616/0.963）与 `data/har_env_pc_mat_stats.npz`（HAR 400 房间材质 + 793 baseline 实例的 I_tx/I_rx：logσ −1.184/0.638，ε 4.884/1.177，t 0.1/1，I_tx 0.345/0.554，I_rx 0.277/0.516）。两语料 `PCSceneCorpus`/`SionnaHarV2Corpus` 增 `env_mat_stats` 并在 `scene_env_points` 统一应用；loc mat6/mat7 与 HAR mat6/mat8 配置已填 `data.env_mat_stats`。
2. **PointPatchTokenizer 中心坐标错配（确认）**：`build_scene_patches` 的 patches xyz 是米制绝对坐标（scene_0 范围 −0.1~14.5m），而 `center_norm` 是 bbox 归一化 [−1,1]；`PointPatchTokenizer.forward` 做 `patches - center_norm` → 相对坐标错配（mean abs 4.68、std 3.98，而非局部小量）。修复：`build_scene_patches` 把 `patches[..., :3]` 用同一 bbox 归一化到 [−1,1]（附加列保持已标准化特征），`PointPatchTokenizer` 的 `norm_patches_xyz - center_norm` 成为正确局部坐标（修复后 rel std 0.24、absmax 1.28）；`csi_jepa/fm_baseline.py` 手写 patch 构造同步修复。
- **影响与纪律**：两问题均为**全臂共有/影响所有点云输入**——此前所有含 scene token 的既有 ckpt/结果（HAR v3 scratch/ft/probe/raw/delta、LOC_fast、PC_pc_sionna/PC_v3har 等）是在旧（错误）相对坐标+原始材质尺度下训练/评测的，**不可与新代码结果直接混比**；旧结果仅作历史参考。新实验（loc_v3 全臂、HAR C1 材质/C2 film/cross 及重跑 concat pc 基线）统一用修复后代码从零训练；`eval_v3_ckpt` 对旧 ckpt 复评也会因输入处理变化而失配（仅用新 ckpt）。
- 修复后冒烟：loc_v3 pc/mat7（scene split, 20 场景 batch128）与 HAR mat6（raw rx7 2 batch）通过、产物已清；loc_v3 mat6/mat7 配置与 HAR mat6/mat8 配置更新 `env_mat_stats`。因 HAR 旧基线（raw aligned 0.680/0.640、delta 0.800/0.778）属 pre-fix，C1/C2 比较需同时重跑 post-fix 的 concat xyz 基线（`V3HAR_raw_rx7_recipe_aug_aligned` 配置同 raw，重新跑一次即可）。

**D94 loc_v3 五臂结果（2026-12-24，修复后代码；scene-disjoint 799/200，test 200 未见场景）**：

| run | mean err (m) | median (m) | p75 (m) | %<1m | train loss 末 |
|:--|:--|:--|:--|:--|:--|
| `LOCv3_none` | 3.990 | 3.970 | 5.079 | 4.55% | 2.037（均值停滞） |
| `LOCv3_pc` | 4.315 | 4.141 | 5.847 | 4.58% | 0.022（记忆 train 场景） |
| `LOCv3_onehot` | 4.051 | 4.126 | 5.158 | 3.41% | 0.051 |
| `LOCv3_mat6` | 4.408 | 4.144 | 5.753 | 3.00% | 0.024（记忆） |
| `LOCv3_mat7` | **3.014** | **2.599** | 4.252 | **13.71%** | 0.023（记忆） |

- **mat7 是首个未见场景定位上的明确正结果**：mean 3.014 vs none 3.990（**−24.4%**）、median 2.599 vs 3.970（−34.5%）、%<1m 13.7% vs 4.6%（+9.1pp）；逐场景配对 mat7−none = **−0.976 ± 0.109 m**（t=−9.0），**72.0% 场景更好**；vs pc −1.301m（75% 场景更好）。
- **pc/mat6 在未见场景上失败且劣于 none**（4.315/4.408 vs 3.990）：train loss 0.022/0.024 说明场景 token 把 799 个训练场景完全记忆，换到 200 个未见场景后几何 token 失效；onehot 4.051 同样无泛化（未见 scene id 结构性失效）。
- **mat6 vs mat7 唯一差别是 I_tx 列**（mat6=标准化 logσ/ε/t；mat7=+I_tx，Tx 坐标来自 run.json 已知，非 UE 标签）：mat6 4.408 → mat7 3.014（−1.39m）——**Tx 坐标/辐射信息是解锁未见场景泛化的关键**，与 ChannelFM-GT 的 coordinate radiation map 机制判断一致（我们此前删掉/忽略的正是 Tx 位置锚点）。
- **反捷径探针（LOCv3_mat7 ckpt，eval 期 scene token 批内错配）**：base 3.014m → perm 3.729m（+0.715m；median 2.599→3.306；%<1m 13.7%→10.7%）→ 模型确实消费环境 token 内容（错配变差，但未坍塌到 none 水平，因 test 场景本就未见、perm 仍来自同分布未见场景）。
- **缺口**：单 seed（所有臂同 seed 3407，初始化/数据序已对齐）；200 test 场景；mat7 的 I_tx 是点列形式（非 2D 坐标辐射图）；需第二 seed 复核，且 HAR 中心任务的 C3 坐标辐射图机制组优先级上调。

**D94c 补：见过的场景、没见过的样本（2026-12-24，人工要求）**：现有 scene-split 五臂把训练场景的全部 480 快照都用于训练（train scenes 无 held-out 样本），无法评"同场景未见样本"；新增三份 `configs/loc_v3_eval_interp_{pc,mat6,mat7}.yaml`（`split: interp`：每场景轨迹前缀 432 快照 train / 尾部 48 快照 test；999 场景 → **431,568 train / 47,952 test**；`channel_stats_cache` 用 interp 口径 `loc_v3_stats_8x256_s1000.npz`；`pc_csi_downstream_fp.py` 的 `train_frac` 按 split 类型分流修正）。冒烟通过。该口径与旧 D93 `LOC_fast_*` 的 interp 协议一致，但必须如实标注为"同场景轨迹内插/外推"（报告 §5.11 指出的泄漏风险），不能与 scene-disjoint 结果混作未见场景泛化结论；此口径下 onehot 在 test 场景 id 上学过训练快照，是有效的 seen-scene 查表对照。

**D94c + mat7 第二 seed 结果（2026-12-25，人工执行）**：

| run（interp seen-scene / 47,952 test） | mean (m) | median | p75 | %<1m |
|:--|:--|:--|:--|:--|
| `LOCv3_interp_none` | 4.089 | 3.968 | 5.319 | 4.7% |
| `LOCv3_interp_pc` | 0.627 | 0.418 | 0.721 | 85.5% |
| `LOCv3_interp_onehot` | 0.761 | 0.517 | 0.902 | 78.8% |
| `LOCv3_interp_mat6` | 0.634 | 0.417 | 0.725 | 85.1% |
| `LOCv3_interp_mat7` | **0.589** | **0.377** | 0.680 | **86.4%** |

- **同场景未见样本上 scene 条件化全部生效**：pc−none = **−3.462 m**（98.2% 场景更好，t=−56.4）；pc 显著优于 onehot：**pc−onehot = −0.134 m**（pc 在 67.7% 场景更好，t=9.8）→ 点云几何内容在见过场景上明确优于场景 id 查表；mat6≈pc（+0.007m，t=1.3 ns）；**mat7 再优于 pc：−0.038 m / −6.1% mean（median −9.8%，62.2% 场景更好，t=−6.2，95% CI [−0.050,−0.026]）**；mat7−onehot = −0.172m（76.7% 场景，t=−12.8）。
- **未见场景（scene-split）mat7 第二 seed 复核**：`LOCv3_mat7_s2` = 2.978m / median 2.506 / %<1m 17.45% vs s1 3.014/2.599/13.71% → seed 差 −0.036±0.079m（t=−0.5，ns；per-scene corr 0.79）；两 seed 相对 none(3.990m) 均 **−0.98m / −24~25%**（s1 配对 t=−9.0，72% 场景更好）→ **未见场景增益稳定复现**。
- **汇总判读**：① 见过场景/未见样本：环境条件化（pc/mat）相对 none 是压倒性增益（0.59–0.63 vs 4.09），且点云几何 > onehot，mat7 最佳；② 未见场景：普通 pc/mat6/onehot 无一泛化（train loss 0.02 记忆训练场景；4.05–4.41 劣于 none 3.99），**唯一泛化的是 mat7（材质+Tx 辐射）**；③ 因此"点云在定位上是否有效"取决于**是否含 Tx 坐标/辐射锚点**与**评估是否跨场景**：含 Tx 辐射的 mat7 同时赢在见过场景（小幅）和未见场景（大幅），这正对应 ChannelFM-GT 的 coordinate radiation map 机制；④ 单 seed 限制：mat7 scene-split 已双 seed 复现，interp 五臂仍单 seed（pc/onehot/mat6/mat7 同 seed 对齐）。

### 13.25 HAR loc 对齐矩阵（D95，2026-12-25；看到定位提升后在感知任务上复核）

**动因**：定位上 mat7 在 seen 与 unseen 场景均提升，但 HAR 此前一直零增益；需把 loc_v3 的 run 配置搬回 HAR（中心仍是感知任务），优先"见过的场景、没见过的样本"，并同做"未见场景"。新增 `mat8`（感知任务 rx 已知、I_rx 不泄漏标签）与 `pc_tx`（普通 xyz 点云 + I_tx，4D）两组。

**配置与控制变量（已尽最大努力对齐 loc_v3 run 配置）**：
- 新配置 `configs/sionna_har_v3_raw_rx7_recipe_matched.yaml`：与 loc_v3 同配方——PCSIJEPA dim256 depth8 heads4 ffn1024 dropout0.1 / scene_fusion concat / n_patches64 patch_size32；AdamW lr 1e-3（head+backbone）/ wd 0.05 / cosine + warmup **2** / grad_clip 1.0 / **20 epochs** / **无数据增强** / **label_smoothing 0.0**（= loc_v3 finetune 配方；相对此前 HAR raw 最优 recipe_aug 的 50ep + augment + LS0.1 + warmup3 是有意对齐改动）。
- 新增 env_source：`pc_tx`（xyz+I_tx 4D）、`mat7`（6D 材质+I_tx 7D，与 loc_v3 mat7 定义一致）、已有 `mat6`（6D）、`mat8`（6D+I_tx+I_rx 8D，仅感知任务可加）；布局感知场景键 `pc_tx/mat7/mat8`（I_tx 依赖 (room,layout) 的 tx 坐标；mat6 仍 room 级）；`pc_tx` 的 I_tx 用 stats 第 4 列（index3）标准化（不取 log），mat7/8 用 `apply_feat_norm(log_sigma=True)`。
- 训练集统计（无泄漏）：`data/har_env_pc_mat_stats_prod.npz`（prod split 399 train rooms / 792 baseline 实例）、`data/har_env_pc_mat_stats_room.npz`（room split 320 train rooms / 635 实例）；loc 侧同理仅用 train scene 0–799。`--env-mat-stats` CLI 可覆盖（prod 默认 / room 传 room stats）。
- 两种 split：① **见过的场景、没见过的样本** = HAR `prod` split（生产级 85/15：train 14,532 窗 / test 2,436 窗；train rooms 399，test rooms 264，263 重叠）；② **未见场景** = `--split room`（`room_holdout=80`：train 13,386 窗/320 房间，test 3,582 窗/80 房间，零重叠；20% 比例与 loc scene-split 800/200 一致）。
- 七臂：`none`（scene_mode none）/ `pc`（xyz，mode pc）/ `onehot`（mode onehot）/ `pc_tx` / `mat6` / `mat7` / `mat8`（均 env_source + mode pc）。
- channel_std 缓存：prod 后缀五份已就绪（`..._ant4_sc256_rx7_c5` + `_pc_tx/_mat6/_mat7/_mat8`，同一 raw 统计复制）；room split 的 `sionna_har_v2_stats_har_room_ant4_sc256_rx7_c5.npz` 由 room_holdout 训练窗子样现算并复制后缀。
- **必须告知的条件差异（loc_v3 → HAR）**：① 数据集/输入：loc_v3 CSI 为单快照 complex re/im (8×256 → 32 CSI tokens, SNR20)，HAR 为 raw 窗 CSI 幅度 (7168×300 → 280 CSI tokens，7 RX×4 ant×256 SC×300 帧)；② 任务头/损失：loc 为 XY 回归 SmoothL1，HAR 为 10 类分类 CE；③ batch size：loc 256，HAR 64（7168 通道输入显存约束）；④ split 语义：loc interp 为逐 scene 轨迹 90/10、scene split 800/200；HAR prod 为生产级 85/15（room 重叠）、room holdout 80/400=20%；⑤ 评估指标：mean/median 误差 vs overall/macro acc。
- 冒烟：`pc_tx` / `mat7`（prod split，batch64，2 batch）通过、产物已清；`pc_tx/mat6/mat7/mat8` CPU 归一化/形状检查通过（mat7 7D、mat8 8D、pc_tx 4D，有限且均值/方差量级正常）。

**两个 inline 问题的回答（记录）**：
- **仿照/复现深度够了吗**：输入信息层面已接近（6D 材质点云 Eq3-4 + Tx 辐射锚点 + 预处理修正），Tx 辐射正是 loc 正结果的关键；但架构上仍不完整：ChannelFM-GT 的 coordinate radiation map 是独立 2 通道 2D 图 + 专用坐标图编码器（当前只是逐点 I_tx 标量列）；跨模态 Transformer 融合仅实现可选 film/cross 轻量版（未验证）；结构化多径解码器/Hungarian 匹配/对抗训练、WiFo-M² ContraSoM 对比对齐、WWM MMoE 未实现。结论：机制探针层面找到了核心缺失因子，忠实复现层面还不够（C3 2D 坐标辐射图编码器为下一步）。
- **材质量纲爆炸问题是否影响当前评估**：已修复（D94b）并被 loc_v3 全部 5 臂使用（pointcloud.py 16:22 修复后各 run 启动，mat6/mat7 配置含 `env_mat_stats`，且 pc/none/onehot 不受材质列影响）→ loc_v3 结果不受影响。pre-fix 的旧 HAR/LOC 结果/ckpt 受污染不可与之后结果比；本次 D95 HAR 矩阵统一用修复后代码 + train-split 统计（prod/room 各一份），无残留影响。

**D95 结果（2026-12-26，人工执行七臂 × 两 split；matched 配方 20ep 无增强）**：

prod（见过场景/没见样本；test 2,436 窗；锚点 none 0.6585/0.6244）：

| arm | overall | Δ acc | macro | Δ macro | per-class win/lose | train acc |
|:--|:--|:--|:--|:--|:--|:--|
| pc | 0.6613 | +0.29pp | 0.6296 | +0.52pp | 6/3 | 0.806 |
| onehot | 0.5378 | **−12.07pp** | 0.5231 | −10.13pp | 2/8 | 0.974（记忆） |
| pc_tx | 0.6778 | +1.93pp | 0.6539 | +2.95pp | 7/2 | 0.833 |
| mat6 | 0.6671 | +0.86pp | 0.6341 | +0.97pp | 5/4 | 0.819 |
| mat7 | 0.6728 | +1.44pp | 0.6452 | +2.09pp | 8/2 | 0.872 |
| **mat8** | **0.6925** | **+3.41pp** | **0.6660** | **+4.16pp** | **9/1** | 0.893 |

room（未见场景；test 3,582 窗；锚点 none 0.6614/0.6179）：

| arm | overall | Δ acc | macro | Δ macro | win/lose |
|:--|:--|:--|:--|:--|:--|
| pc | 0.6801 | +1.87pp | 0.6429 | +2.49pp | 8/2 |
| onehot | 0.6173 | −4.41pp | 0.5956 | −2.24pp | 4/6 |
| pc_tx | **0.6879** | **+2.65pp** | **0.6502** | **+3.23pp** | 8/1 |
| mat6 | 0.6723 | +1.09pp | 0.6422 | +2.42pp | 7/3 |
| mat7 | 0.6845 | +2.32pp | 0.6532 | +3.53pp | 7/3 |
| mat8 | 0.6787 | +1.73pp | 0.6358 | +1.79pp | 7/3 |

**判定（D95）**：
- **HAR 首次出现环境条件化的系统性正增益**：prod 上 pc_tx +1.93 / mat7 +1.44 / **mat8 +3.41pp（macro +4.16pp，10 类 9 胜 1 负）**；room 上全部含信息臂为正（pc_tx +2.65 / mat7 +2.32 / pc +1.87）。此前所有 HAR 条件化零/负结果均在 pre-fix 代码 + 未对齐配方下测得——修复中心坐标/材质量纲 + loc 对齐配方（20ep 无增强 LS0）后，增益显现。
- **与定位的机理同构**：Tx 辐射锚点是关键——prod 上 pc_tx(+1.93) > mat6(+0.86)≈pc(+0.29)，mat8(+3.41) > mat7(+1.44) > mat6；含 I_tx+I_rx 双锚点的 mat8 最佳；room 上 pc_tx 最佳（+2.65）。增益集中在 walk/type_keyboard/fall/stand_up 等此前弱类。
- **onehot 双向皆负**（prod −12.07pp，train 0.974 记忆）：HAR 生产级划分下场景 id 是纯查表噪声——再次确认点云内容（几何/材质/Tx 锚点）才是增益来源，与定位 pc>onehot 结论一致。
- **幅度对照（诚实声明）**：定位 seen-scene pc−none = −3.46m（−85%），HAR prod mat8−none = +3.41pp——任务可分性差异决定了增益幅度；且 HAR 单 seed、2,436 test 窗，+3.41pp 的置信区间未量化（下一步多 seed）。
- **待办**：① mat8 prod/room 多 seed（`--train-seed 3408/3409`）确认 +3.4pp 稳健性；② post-fix concat 基线与 recipe_aug（50ep+aug）组合的 mat8（matched 配方无增强，可能非 HAR 最优训练配置——mat8 + recipe_aug 或再高）；③ C3 坐标辐射图编码器（2D map + 独立编码器 + cross-attn）按 loc/HAR 一致机制实现；④ loc 侧 mat8（Tx+Rx 双锚）不可行（Rx=标签），但可比 loc 的 mat7 vs HAR mat8 的对称性已隐含验证。

**D95 多 seed 复核（seed2=3408，2026-12-26，人工执行六条；同一划分/test 集，仅换初始化+数据序）**：

overall / macro 两 seed（Δ 为同 seed 内相对 none）：

| split | arm | seed1 | seed2 | 均值 | Δ 均值 | macro Δ 均值 | 判定 |
|:--|:--|:--|:--|:--|:--|:--|:--|
| prod | none | 0.6585 | 0.6630 | 0.6608 | — | — | 锚点 |
| prod | pc_tx | 0.6778 (+1.93) | 0.6572 (−0.58) | 0.6675 | +0.68pp | +1.05pp | **符号翻转，未确认** |
| prod | mat8 | 0.6925 (+3.41) | 0.6741 (+1.11) | 0.6833 | **+2.26pp** | +2.73pp | 均正，幅度较单 seed 下调 |
| room | none | 0.6614 | 0.6653 | 0.6634 | — | — | 锚点 |
| room | pc_tx | 0.6879 (+2.65) | 0.6929 (+2.76) | 0.6904 | **+2.71pp** | **+4.17pp** | 两 seed 几乎重合，最稳 |
| room | mat8 | 0.6787 (+1.73) | 0.6991 (+3.38) | 0.6889 | **+2.56pp** | +3.55pp | 两 seed 均正，确认 |

per-class 准确率与变化（每类三列 = 两 seed 均值 acc；Δ = 相对同 seed none 的两 seed 均值变化，括号内 s1/s2 分列，单位 pp）：

prod（seen-scene）：

| class | none 均值 | pc_tx 均值（Δ） | mat8 均值（Δ） |
|:--|:--|:--|:--|
| walk | 0.604 | 0.604 (+0.0, −1.1/+1.1) | 0.621 (+1.8, +6.4/−2.9) |
| walk_slow | 0.689 | 0.707 (+1.9, +3.1/+0.7) | 0.682 (−0.7, −4.4/+3.1) |
| jog | 0.786 | 0.771 (−1.4, +0.0/−2.9) | 0.816 (**+3.0**, +1.8/+4.3) |
| stand_idle | 0.878 | 0.886 (+0.8, +3.9/−2.3) | 0.907 (**+2.9**, +2.7/+3.1) |
| wave | 0.864 | 0.859 (−0.4, +1.7/−2.6) | 0.896 (**+3.2**, +3.9/+2.6) |
| type_keyboard | 0.761 | 0.788 (+2.6, +7.5/−2.3) | 0.786 (+2.4, +5.6/−0.8) |
| sit_down | 0.302 | 0.369 (**+6.7**, +7.9/+5.6) | 0.349 (**+4.8**, +4.8/+4.8) |
| stand_up | 0.515 | 0.573 (**+5.8**, +0.3/+11.2) | 0.573 (**+5.8**, +6.7/+4.9) |
| fall | 0.339 | 0.363 (+2.4, +10.7/−6.0) | 0.411 (**+7.1**, +13.1/+1.2) |
| bend_pickup | 0.531 | 0.453 (**−7.8**, −4.5/−11.1) | 0.500 (−3.1, +1.0/−7.3) |

room（unseen-scene）：

| class | none 均值 | pc_tx 均值（Δ） | mat8 均值（Δ） |
|:--|:--|:--|:--|
| walk | 0.583 | 0.591 (+0.8, −1.3/+2.8) | 0.602 (+1.8, −2.2/+5.8) |
| walk_slow | 0.663 | 0.648 (−1.5, +0.5/−3.4) | 0.623 (−4.0, −3.2/−4.8) |
| jog | 0.821 | 0.810 (−1.2, +0.0/−2.4) | 0.799 (−2.2, +2.9/−7.4) |
| stand_idle | 0.913 | 0.912 (−0.1, +2.6/−2.9) | 0.909 (−0.4, +1.3/−2.2) |
| wave | 0.826 | 0.853 (**+2.6**, +2.9/+2.4) | 0.864 (**+3.7**, +3.3/+4.2) |
| type_keyboard | 0.807 | 0.869 (**+6.1**, +8.0/+4.3) | 0.859 (**+5.1**, +5.7/+4.6) |
| sit_down | 0.313 | 0.424 (**+11.1**, +8.1/+14.1) | 0.399 (**+8.6**, +3.5/+13.6) |
| stand_up | 0.514 | 0.564 (**+5.0**, +5.1/+4.9) | 0.616 (**+10.2**, +10.4/+10.0) |
| fall | 0.238 | 0.398 (**+16.0**, +5.8/+26.2) | 0.364 (**+12.6**, +1.9/+23.3) |
| bend_pickup | 0.439 | 0.468 (+2.8, +0.5/+5.1) | 0.438 (−0.1, −5.9/+5.7) |

**多 seed 判定**：
1. **未见场景（room）条件化增益稳健**：pc_tx +2.71pp（两 seed 差 0.11pp）、mat8 +2.56pp，macro +4.17/+3.55pp——HAR 上最可信的正结果。
2. **prod mat8 平均 +2.26pp 为正但较单 seed 头条（+3.41）下调**；prod pc_tx 符号翻转未确认——prod 方向的主张需 recipe_aug 批或 3+ seed。
3. **种子噪声地板 ±1–2pp**（同臂换 seed：none 0.4pp、条件臂 1.8–2.1pp）→ 单 seed <2pp 差异一律不可当证据（与 D92b 教训一致；D95 中 prod pc +0.29pp 属噪声）。
4. **增益集中在环境上下文敏感的弱类**：room 上 sit_down（+8.6~+11.1）、stand_up（+5.0~+10.2）、fall（+12.6~+16.0）、type_keyboard（+5.1~+6.1）、wave；prod 上 mat8 九类为正（除 bend_pickup −3.1）；pc_tx 半数类别两 seed 反号（单 seed 不可靠）。fall 类 test 样本最少，s2 波动最大（+26.2pp），读数以两 seed 均值为准。
5. 与定位对照：定位 mat7 未见场景 −0.98m（两 seed 稳定）；HAR 未见场景 pc_tx/mat8 +2.5–2.7pp（两 seed 稳定）——**跨任务、跨 seed 的"环境条件化在未见场景上有效"互证成立**。

### 13.26 真实数据接入：room515（ESP32 新采集）+ room638 更新点云（D96，2026-12-26）

**人工决策**：① 真实数据集上**不做含材质点云**（mat* 不适用）；② 515 = 5 类（空房间 BASE + 4 单人动作）；③ 窗长 3s（trials.csv cue_start_s/cue_stop_s，实测 2.815–3.193s）；④ 采样率远低于标称 100Hz 则不强行重采到 100Hz（实测 burst：包间中位 7.7µs / burst ~9 包 @197Hz / burst 间隔 p90 46ms；3s 窗内中位 268 包 ≈ **89.3Hz 有效率**，故重采样网格按 100Hz 名义、burst 覆盖率 100% 无需特殊填充）；⑤ 638 map.pcd 已更新（更符合采集时情况，坐标系未变）；⑥ unseen-scene 允许 sim→real 路线。

**515 数据清洗与缓存（`build_515_cache.py` → `data/room515_cache/`）**：
- 解析 20 场次（single 8 / double 12）的 `*_data.npz`（36,250 包 × 128 SC complex64）+ `trials.csv`；
- **仅单人 8 场次入 5 类任务**：每场次 4 动作 × 5 有效重复（cue 窗 ≈3s）+ 有效 BASE；**BASE 无 cue 列** → 用 [start_s, end_s]（30s 空房间）中段切 3s 窗（每场次 1 个有效 BASE → 最多 ~8 窗中取中段 1 窗，实际 9 个 BASE 样本）；
- **burst 感知重采样**：cue 窗内包线性插值到 T_CANON=300（3s@100Hz 名义网格）；距最近真实包 >0.15s 的网格点标无效并记录 valid_frac（实测全部 1.00——burst 密度足够）；过滤 validity≠有效（15 条）；
- 产物：`csi_amp.npy (169,128,300) f32` / `labels.npy` / `mask5.npy` / `meta.json`（TX (1.34869,-5.39668,0.814407)、RX (1.14869,-7.49668,0.814407)，人工提供）；5 类分布 {空房间 9, 正常走过 40, 快走急停 40, 快速挥手 40, 原地热身 40}；双人 12 场次暂不入任务（label=-1 预留）。

**515 环境点云（`export_515_env_pc.py` → `data/room515_map/env_room515.npz`）**：
Map_room515/map.pcd（68,089 点 xyz+intensity，真实扫描无材质）→ `xyz (M,3)` / `xyz_itx (M,4)` / `xyz_itx_irx (M,5)` + itx/trx z-score 统计 + tx/rx/r_h（R_H=5.0；I_tx 覆盖 41,525 点、I_rx 39,685 点）。

**638 点云更新（`export_638_env_pc.py` → 重生成 `data/room638_map/env_room638.npz`）**：
人工更新 `Intel5300_CSI_dat2csv/Map_room638/map.pcd`（24,768 点）→ `build_room638_map.py` 重清洗（24,661 点，封门+剔外）→ 发现旧 `env_room638.npz`（25,183 点，今日 11:07 生成）基于旧清洗版已过期 → 重生成同 schema npz（xyz 与 load_map_points 逐位一致；I_tx 11,950 / I_rx 21,314 覆盖点；旧文件备份 `env_room638_old25183.npz`）。注意：room638_downstream 的 `cache_env` 只读 `load_map_points()`（xyz），已自动用新点云；`env_room638.npz` 的辐射列供 pc_tx/pc_trx 臂使用（脚本侧尚未接入——638 下游仍 xyz-only，接入待 D96c）。

**515 下游（`csi_jepa/room515_data.py` + `har_515_downstream.py` + `configs/har_515.yaml`）**：
镜像 638 管线（cls 头/probe-ft-scratch/部分迁移/独立 DataLoader generator/cosine+warmup2+clip）；`env_source ∈ {pc, pc_tx, pc_trx}`（无材质）；split `seen`（样本级分层 85/15：144/25）| `session`（`--holdout-session S04_P2_01` 整场留出：148/21——同房间不同会话，严格说仍是见过场景，跨房间 unseen 走 sim→real）。har_csi 几何：128 ch × 300 t，patch (16,100) → grid (8,3)=24 CSI tokens。冒烟（pc_tx seen 2 batch）通过。
**注意（515 数据规模）**：169 样本（train 144）远小于 v3 合成（14,532）——结果方差大，结论以相对臂差为主；onehot 在单场景 515 上退化为常数（n_scenarios=1 时 pc_tx 与 onehot 无对照意义，矩阵只设 none/pc/pc_tx/pc_trx）。

**真实数据矩阵（D96 命令交付；等 GPU）**：
- 515 seen（144 train/25 test）：`{none, pc, pc_tx, pc_trx}` × `har_scratch`（matched 配方 20ep）；
- 515 sim→real：`--pretrained` 各仿真 ckpt（PC_v3har raw 几何不匹配 128×300 → tokenizer 重初始化；先试 `PC_pc_sionna`）零样本 probe 与 finetune；
- 638 seen：`har_room638_downstream.py` 用新 map 重跑 `{none, pc}` × `har_room638_matched.yaml`（用户已建）+ pc_tx/pc_trx 接入后补两臂；
- 638↔515 跨房间互测与 v3+real 混合训练：后续批次。

**D96 真实数据结果（2026-12-26，人工执行 A–D + agent 诊断修正）**：

**① R515 首轮全部崩塌（acc 0.240 = 多数类；含 ft_sionna）——根因 = 欠训练，非数据**：
- 标签对齐已验证：逐包 label 字段 vs cue 窗 100% 一致（S01_P1_01 全部有效 trial 的窗内逐包标签 top-1 = 试次标签；BASE 中段窗 205/205 空房间）→ 缓存/清洗无 bug；
- 根因：144 train / batch 64 → **每 epoch 仅 3 步 × 20 ep = 60 步**，loss 冻结 ~1.52（≈ln5）、train acc 停在 0.236（多数类率）；
- 修正 = tiny 配方（`configs/har_515_tiny.yaml`：batch 16 / 100 ep / warmup 5 ≈ 900 步）：train acc 0.986、test 0.640 → 任务本身可学；638 同建 `configs/har_room638_tiny.yaml`（batch 32 / 100 ep）。

**② 515 修正后矩阵（tiny 配方 2–3 seed；seen split，test 25）**：

| arm | acc 各 seed | 均值 | Δ vs none 均值 |
|:--|:--|:--|:--|
| none | 0.640 / 0.360 | 0.500 ±0.14 | — |
| pc | 0.520 / 0.520 / 0.480 | 0.507 | ≈0（−12/+12pp 反号） |
| pc_tx | 0.480 / 0.480 / 0.440 | 0.467 | −4.0pp |
| pc_trx | 0.560 / 0.560 / 0.240 | 0.453 | −10.0pp |

**③ R638 新点云矩阵（18 类，matched 配方 20ep；test 167）**：none **0.3952** / pc 0.3713（−2.4pp）/ pc_tx 0.383（−1.2pp）/ pc_trx 0.353（−4.2pp）；tiny 配方（3000 步）none = pc = 0.347（过拟合档，matched 20ep 更优）。

**判定（真实数据 · 诚实版）**：
1. **515 现状无法分辨条件化效应**：none 两 seed 差 0.64/0.36 → 种子噪声地板 **±14pp**，25 样本 test 每 1 样本 = 4pp ≫ 任何预期效应。515 当前价值 = sim→real 迁移试验台 + 管线打通；要可分辨需 k-fold（5×34）或扩采集。
2. **638 真实数据上点云条件化无增益**（pc/pc_tx/pc_trx 均 ≤ none，−1.2~−4.2pp；单 seed）。与 v3 仿真 room pc_tx +2.71pp（两 seed 稳健）形成对照。候选因素：① 真实点云粗糙（Polycam 扫描 vs 仿真精确 mesh）；② Tx/Rx 人工目测坐标误差污染辐射列（638 rx z 精度低）；③ 真实硬件信息量小（Intel5300 3RX×30SC / ESP32 1RX×128SC vs 仿真 7RX×4ant×256SC）；④ 18 类任务可分性低（none 0.395）。
3. **跨域总结**：环境条件化增益目前**只在仿真域成立**（v3 room pc_tx/mat8 两 seed 稳健 +2.5–2.7pp；定位 loc_v3 mat7 −24%）；真实域（638/515）未见——真实点云质量与收发标定精度是下一个待控制变量。
4. `_har_0/1/2.sh` 为人工自维护启动脚本，agent 永不触碰/编辑（人工指示 2026-12-26）。

**D96c 坐标敏感性扫描 v1 作废 + 测量有效性发现（2026-12-26，agent 执行）**：
- `sweep_638_calib.py` v1 结果作废：`make_cache_env` 硬编码 base npz 路径，`--env-npz` 被忽略 → 8 个扰动 run 全部在**同一输入**上训练（rx_z+0.3 变体 npz 与 base 逐位相等已验证；pc_tx 本就不用 I_rx）。
- **更重要的发现：638 matched 配方训练存在 ~10pp 运行间非确定性**——同 config + 同 seed 3407 + 同数据的一批 run 产出 acc {0.383, 0.2934×4, 0.3174, 0.3353, 0.3952, 0.3473}（cuDNN 原子操作非确定性 × 638 下游无显式 DataLoader generator/无 deterministic 旗标）。
- 修复：① `--env-npz` 透传进 `make_cache_env`；② `torch.backends.cudnn.deterministic=True / benchmark=False`；③ train_loader 显式 generator（D92b 同款）。复现性双跑验证中（GPU1）。
- **影响评估**：638 单 run 对比（含"真实域条件化无增益"结论）在确定性建立前**不可靠**；515 kfold（GPU0 在跑）用 5 折平均天然抑制该噪声但未加旗标（读数仍有效，方差略高）；v3 合成域结论受影响较小（D95 关键 delta 均为两 seed 一致方向）。后续 638/515 全部 run 需 deterministic 旗标或多 run 均值。

**D96c v2 结果（确定性代码，2026-12-26/27）**：
- **复现性验证通过**：R638_pc_tx 同命令双跑 = 0.3234 / 0.3234（逐位一致）；sweep 中 4 个 rx 扰动（不影响 I_tx）= base 0.3234 精确相等 → 同输入同输出，确定性成立。
- **638 确定性矩阵（18 类，matched 20ep，test 167）**：none **0.3713** / pc 0.3593（−1.2pp）/ pc_trx 0.3533（−1.8pp）/ pc_tx 0.3234（−4.8pp）——**环境臂全部为负，测量现在可信**。
- **坐标敏感性曲线（pc_tx，8 扰动确定性）**：base 0.3234；tx_x+0.5 → 0.2994、tx_x−0.5 → 0.3473、tx_y+0.5 → 0.3114、tx_y−0.5 → **0.3593**；rx 扰动 → 0.3234（不变，构造性）。
- **判读**：① 模型**确实消费** I_tx 列（±0.5m 扰动改变 acc ±2–6pp，非死输入）；② 但响应**非单调/无系统方向**（同一 0.5m 位移方向不同结果差 6pp，且 tx_y−0.5 扰动反而比真值更好）→ I_tx 在 638 上表现为"噪声扰动旋钮"而非可用信息；③ 即便使用真值坐标（人工核验），pc_tx 仍 −4.8pp → **"标定精度"假说被排除**：638 缺增益不是坐标不准的问题，而是真实点云/硬件信息量/任务可分性的结构性差距（或 638 单房间 + Intel5300 3RX×30SC 下环境信息本就冗余——CSI 已隐含场景）。
- **跨域终局（当前证据）**：仿真域（v3/loc_v3）条件化增益稳健成立（定位 −24% 误差、HAR room +2.5–2.7pp 两 seed）；真实域（638 确定性矩阵）条件化一致为负。差异不在坐标标定，指向真实数据的点云质量与 CSI 信息量差距。
- 515 kfold 40 runs 进行中（GPU0，19/40）；HAR95aug 组在另一台机器训练中。

**D96d 515 五折结果（2026-12-27，agent 代跑；每臂 10 runs = 5 折 × 2 seed，配对统计有效）**：

| arm | acc 均值±std | macro | 配对 Δ vs none（同折同 seed） |
|:--|:--|:--|:--|
| none | **0.479 ± 0.084** | 0.435 | — |
| pc | 0.391 ± 0.105 | 0.338 | **−8.8pp ± 4.2（t=−2.1，显著为负；仅 30% 折更好）** |
| pc_tx | 0.438 ± 0.103 | 0.400 | −4.2pp ± 5.4（ns，40% 折更好） |
| pc_trx | 0.428 ± 0.133 | 0.362 | −5.1pp ± 4.7（ns，30% 折更好） |

- 515 五折把噪声从 ±14pp（单 split）压到 ±4–5pp（折均）——首次在真实数据上得到有误差条的臂差；kfold 代码：`Room515HAR.split('kfold')` + `har_515_downstream.py --split-mode kfold --fold k`。
- **515 与 638 结论一致**：真实数据上环境条件化 ≤ none（515 甚至 pc 显著为负）；515 的 pc_tx（−4.2 ns）方向上好于 pc（−8.8 显著负）——Tx 辐射列在真实域有"减害"迹象但无增益。

**D96 跨域总判读（两域四组有效测量后的终局）**：
1. **仿真域**：环境条件化增益稳健成立——定位 loc_v3 mat7 未见场景 −24% 误差（两 seed）；HAR v3 room pc_tx/mat8 +2.5–2.7pp（两 seed）；
2. **真实域**：638（确定性矩阵）与 515（五折配对）一致显示环境臂 ≤ none，pc 在 515 上显著为负（t=−2.1）；
3. **已排除的解释**：坐标标定精度（638 扰动扫描：真值坐标仍 −4.8pp；模型确实消费 I_tx 但响应非单调）；训练/评估测量噪声（638 确定性化 + 515 五折均已建立有效协议）；
4. **存留解释（按可能性）**：① 真实点云质量（扫描噪声/缺失 vs 仿真精确 mesh）；② 真实 CSI 信息量小（Intel5300 3RX×30SC / ESP32 1RX×128SC vs 仿真 7RX×4ant×256SC——环境信息可能已冗余地包含在 CSI 中）；③ 任务结构（真实动作类可分性低，none 0.395/0.479，容量瓶颈在动作判别而非环境）；
5. **对中心问题的回答**："引入点云能否给感知任务带来增益"——仿真域**能**（且 Tx 辐射锚点是关键），真实域**当前不能**（且机制上表现为轻微有害）；下一步要么提升真实点云/标定质量，要么承认"仿真增益 → 真实迁移"存在域鸿沟，将其作为论文的边界刻画（与 C5 对比对齐、C6 prompt tuning 同为待试手段）。

### 13.27 机制仿照组：C3 坐标辐射图 / C5 对比对齐 / C6 Delaunay GNN（D97，2026-12-27；仿真域先行）

**人工决策**：C3/C5/C6 先在仿真数据（v3 HAR raw rx7 matched 配方，prod split）上尝试，真实数据等有结果再说；`_har_*.sh` 人工自维护。

**实现（全部 XRF55_HAR/，RNG 隔离纪律延续——同 seed 下 map/gnn 臂与基线共享 blocks/head 初始化）**：
- **C3 忠实版坐标辐射图（ChannelFM-GT Eq.1–2）**：`RadiationMapEncoder`（`csi_jepa/pointcloud.py`）——场景 bbox → 64×64 俯视网格，TX 通道 + 合并 RX 通道（Eq.2：节点投影 R_m=0.6m 圆内 = 节点高度/3，圆外 0），3×stride2 conv + 1×1 → dim → AdaptiveAvgPool 4×4 = **16 map tokens**；`PCSIJEPA` 增 `map_in_ch/map_out_grid`（map tokens 置于序列最前，RNG 隔离建参）；下游 `--use-map --map-res --map-rm`，`map_imgs_for()` 按 (room,layout) 缓存渲染图（tx/rx 来自 baselines npz；bbox 来自房间 env npz——与 env_source 无关）；dataset 增 `map_key`。对比：旧 pc_tx 的"逐点 I_tx 标量涂色"= 同一信息的最弱注入方式。
- **C5 场景↔CSI 对比对齐（WiFo-M² ContraSoM 式）**：`--ctr-weight`（InfoNCE：同样本 (CSI 池化, 场景 token 池化) 经 Linear(256→128) 投影后互为正对、批内跨样本为负对，τ=0.1，对角=正目标）；投影头与分类头同 lr 组；直击"raw ckpt scene-perm 零下降 = 表征不消费场景内容"的根因。
- **C6 Delaunay GNN 场景编码器（SigMap/Map-as-a-Prompt 式）**：`DelaunayGNNSceneEncoder`——节点=环境点 xyz，邻接=2D Delaunay (x,y) 三角化双向边，2 轮 mean-aggregate 消息传递（残差），按 FPS patch 中心软分配聚合 64 tokens；`--scene-tokenizer gnn`（场景数不同边数不同 → 拼不连通大图一次消息传递，数学等价逐图）；替代 PointPatchTokenizer 的 kNN+PointNet。
- `sionna_har_v2_downstream.py` 加 **deterministic 旗标**（cudnn.deterministic/benchmark=False——D96c 同款；v3 域此前无此旗标，故 D95/HAR95 数字为非确定性抽样，臂内 seed 噪声 ±1–2pp 的结论仍有效，但 C3/C5/C6 对比统一在确定性代码下重跑基线）。

**冒烟**：`--use-map`（pc 与 none 两 variant）、`--ctr-weight 0.2`、`--scene-tokenizer gnn`（块图修复后）全过，产物已清。InfoNCE 首版 bug（target 误用 scenario id → CUDA assert）已修为对角正目标。

**实验矩阵（v3 prod，matched 20ep，确定性代码，seed 3407；每臂 ~1.5h）**：`HAR96_none` / `HAR96_pc`（确定性基线重跑——旧 HAR95 数字为非确定性抽样，不可与确定性 run 混比）/ `HAR96_pc_map`（C3a：pc+图）/ `HAR96_none_map`（C3b：仅图无点云）/ `HAR96_pc_ctr`（C5）/ `HAR96_pctx_ctr`（C5+Tx 辐射）/ `HAR96_gnn`（C6）。判据：相对确定性 none/pc 基线 ≥+2pp（确定性下单 run 可比）为正；C3 若正 → 用论文强度注入同一信息放大增益成立；C5 若正且 scene-perm 下降 → 对比对齐解决"不读场景 token"；C6 vs pc → 图结构 vs patch 编码。

**D97 结果（确定性代码，prod/seen-scene，test 2,436；seed 3407；每臂单 run 可比）**：

| arm | overall | Δ acc | macro | Δ macro | train acc |
|:--|:--|:--|:--|:--|:--|
| none（确定性基线） | 0.6667 | — | 0.6356 | — | 0.592 |
| pc | 0.6663 | −0.04pp | 0.6289 | −0.67pp | 0.812 |
| C3a pc_map | 0.6597 | −0.70pp | 0.6327 | −0.29pp | 0.824 |
| C3b none_map | 0.6580 | −0.86pp | 0.6283 | −0.73pp | 0.804 |
| **C5 pc_ctr** | **0.6847** | **+1.81pp** | **0.6592** | **+2.36pp** | 0.875 |
| C5+Tx pctx_ctr | 0.6671 | +0.04pp | 0.6408 | +0.52pp | 0.990 |
| **C6 gnn** | **0.6814** | **+1.48pp** | **0.6558** | **+2.02pp** | 0.860 |

**判定（D97）**：
1. **确定性基线裁决：prod seen-scene 上普通 xyz 点云条件化 = 精确零**（pc−none = −0.04pp）——与 D95 非确定性 +0.29pp 一致（噪声内），"xyz 点云在见过场景无增益"从"噪声内"升级为"确定性测量事实"。
2. **C3 辐射图（2D 忠实版）为负**：pc_map −0.70pp、none_map −0.86pp——2D 图版注入**不如** mat8 的逐点辐射列（D95 mat8 prod +2.26 两 seed 均值，非确定性代码）。注意 D95 mat8 尚无确定性 run，C3 vs mat8 的严格对比待 deterministic mat8 补跑；但至少 2D 图版没有正增益。
3. **C5 对比对齐 = 本轮唯一把"pc≈none"变成"pc>none"的机制**：pc_ctr +1.81/+2.36pp——证实根因假说（表征不消费场景 token），InfoNCE 强制对齐后点云信息开始被利用；副效应 train acc 0.812→0.875（辅助任务正则化作用）。
4. **C6 Delaunay GNN 编码器 > patch 编码器**：gnn 0.6814 vs pc 0.6663（+1.48/+2.02pp）——图结构编码（保留邻接）优于 kNN patch+PointNet。
5. **pctx_ctr 异常**：pc_tx 列加入后 ctr 增益消失（+0.04pp vs pc_ctr +1.81）且 train acc 0.990——I_tx 标量列与对比对齐相互干扰（或 seed 噪声），组合方式待改进（C3 图版 + ctr 或 mat8 + ctr）。
6. **HAR95aug（recipe_aug 50ep+增强，5 组；无 aug_none；代码含 train_seed 未见 deterministic 旗标）**：prod aug_pc 0.6478 **低于** matched 确定性 pc 0.6663 → recipe_aug 对 raw prod 域整体有害（aug 是为 Δ 域 0.800 配置的）；aug 内 mat8 +0.90pp / pc_tx +1.97pp（vs aug_pc），room aug pc_tx 0.6979 / mat8 0.6762 与 matched 量级相当 → **(2)"继续提升增益"的答案：recipe_aug 不是方向，机制组（C5/C6）才是**。
- **下一步**：组合获胜机制——`gnn + ctr`（C6×C5）、`mat8 + ctr`（确定性 mat8 顺带补齐 D95 归属）、ctr_weight 扫描（0.1/0.5）；room split 的 pc_ctr/gnn（未见场景）；pc_ctr scene-perm 探针验证场景消费。

**D97b 组合与扫描结果（确定性代码，2026-12-27，人工执行 8 条）**：

**① ctr 权重扫描（prod，patch tokenizer，锚 pc 0.6663/0.6289）**：w=0.1 → 0.6687/0.6384（+0.24/+0.95，弱正）；**w=0.2 → 0.6847/0.6592（+1.81/+2.36，最优）**；w=0.5 → 0.6388/0.6106（−2.75/−2.50，train acc 0.994 过拟合）→ **ctr=0.2 是甜点**，倒 U 型曲线。

**② 组合臂（prod）**：`gnn_ctr` 0.6544（train 0.964）——**负交互**（低于 gnn 单独 0.6814 与 pc_ctr 0.6847）；`mat8_ctr` 0.6433（train 0.996）——同样过拟合劣化。模式：pc（xyz）+ ctr 0.2 是"金凤花"配置；加更多信息列（mat8）或更强编码器（gnn）在 16968 窗规模上推高 train acc → 过拟合 → test 下降。

**③ room（未见场景，确定性）**：`room_pc_ctr` 0.6781/0.6428、`room_gnn` 0.6748/0.6280——待确定性 room none/pc 基线（~2 runs）才能定臂差；per-class 弱类仍为 fall/sit_down/bend_pickup。

**当前 prod seen-scene 条件化主线最佳**：**pc + ctr 0.2 = 0.6847 / 0.6592**（vs none +1.81/+2.36pp，确定性单 run 可比）。机制组结论固化：C5 对比对齐（0.2）与 C6 GNN 编码器各自有效、不可叠加；C3 2D 图版无效。

**D97c room 确定性基线补齐（2026-12-27，人工执行 2 runs；未见场景臂差定版）**：

| arm（room，test 3,582，确定性） | overall | macro | Δ acc | Δ macro |
|:--|:--|:--|:--|:--|
| none | 0.6686 | 0.6273 | — | — |
| **pc** | **0.6876** | **0.6491** | **+1.90pp** | **+2.18pp** |
| pc_ctr | 0.6781 | 0.6428 | +0.95pp | +1.55pp |
| gnn | 0.6748 | 0.6280 | +0.61pp | +0.07pp |

**D97 系列最终图景（prod seen vs room unseen，全部确定性代码）**：
- **未见场景（room）**：**普通 xyz 点云 pc +1.90/+2.18pp**——确定性测量下"环境点云在未见场景有增益"首次在 HAR 上直接成立（与 loc_v3 mat7 未见场景 −24%、D95 mat8/pc_tx room 两 seed +2.5–2.7pp 互证）；ctr 在 room 上无叠加（pc_ctr − pc = −0.95pp，轻微过对齐）；gnn 弱正（+0.61/+0.07）；
- **见过场景（prod）**：xyz pc = 精确零（−0.04pp），**对比对齐是唯一钥匙**（pc_ctr +1.81/+2.36pp）——机理自洽：见过房间的 CSI 已隐含场景身份，环境点云冗余，需对比损失迫使消费；未见房间的 CSI 不含该房间特征，点云几何直接提供缺失信息；
- **机制选择规则**：未见场景用 pc（普通点云）即可；见过场景用 pc + ctr 0.2；
- 测量纪律固化：v3 下游已全面确定性化（cudnn.deterministic + 显式 generator），单 run 可比；历史非确定性数字（D95/HAR95 等）仅作方向参考。

**D97d room 矩阵补齐（2026-12-28，人工执行 5 条；room 全矩阵定版，确定性代码）**：

| arm（room，test 3,582） | overall | macro | Δ vs none | Δ vs pc | train acc |
|:--|:--|:--|:--|:--|:--|
| none | 0.6686 | 0.6273 | — | — | 0.838 |
| **pc（xyz）** | **0.6876** | **0.6491** | **+1.90** | — | 0.838 |
| none_map（仅辐射图） | 0.6792 | 0.6325 | +1.06 | −0.84 | 0.792 |
| pc_ctr | 0.6781 | 0.6428 | +0.95 | −0.95 | 0.881 |
| gnn | 0.6748 | 0.6280 | +0.61 | −1.28 | 0.825 |
| mat8（确定性补齐） | 0.6734 | 0.6407 | +0.47 | −1.42 | 0.859 |
| pc_map | 0.6644 | 0.6154 | −0.42 | −2.32 | 0.839 |
| pctx_ctr | 0.6399 | 0.6031 | −2.88 | −4.77 | 0.989（过拟合） |
| mat8_ctr | 0.6175 | 0.5862 | −5.11 | −7.01 | 0.996（过拟合） |

**D97d 判读（room = 未见场景 80 房）**：
1. **未见场景上环境信息确实有效，但"多即是少"**：pc（xyz 点云）+1.90pp 最佳；**none_map（仅辐射图，无点云）+1.06pp 次之**——TX/RX 位置图在未见场景单独携带信息；两者**拼接（pc_map）反而 −0.42pp**（干扰：2D 图 tokens 与 3D 点云 tokens 语义冲突/稀释）。
2. **mat8 增益归属定版（D95 遗留问题）**：确定性 mat8 room = 0.6734，仅 +0.47pp（且低于 pc）——D95 非确定性两 seed 的 +2.5–2.7pp **大部分是运行间噪声**；mat8 的材质列在未见场景没有超越 xyz 的净贡献。
3. **ctr×强环境列 = 过拟合陷阱**（pctx_ctr train 0.989 / mat8_ctr train 0.996，test −2.9/−5.1pp）——对比对齐压力 + 高维环境列在 14532 窗规模上必然过拟合；ctr 只适合裸 pc（金凤花配置再次确认）。
4. **room 最终排序**：pc 0.6876 > none_map 0.6792 ≈ pc_ctr 0.6781 > gnn 0.6748 ≈ mat8 0.6734 > none 0.6686 > pc_map 0.6644 >> ctr×强列 0.62–0.64。**实用结论：未见场景条件化用普通 xyz 点云即可（+1.90pp），任何"增强"（材质/辐射列/图/ctr）在 room 上均无叠加价值。**
5. **两场景对称终局**：seen（prod）xyz=零、pc_ctr +1.81 唯一有效；unseen（room）xyz +1.90 最佳、ctr 无叠加。**"环境点云对 HAR 有效，但增益模式由场景见没见过决定"**——这是可写进论文的完整机制刻画（配合定位域 loc_v3 mat7 未见场景 −24% 的互证）。

### 13.28 D101 语料补充生产：fall 类×环境覆盖均衡增量（2027-01-02，生成机执行）

**任务**（人工指示）：pull 到 927a903 后执行增量计划生产——`har_supp_plan.py`
生成/校验 plan_supp.json → 12 worker `--phase produce --plan-path` 并行生产 →
验收 → 数据回传训练机（bulk 通道，不走 git）。

**计划校验**：`har_supp_plan.py --config har_esp32_v3.yaml --dataset
sionna_har_dataset_v3` 确定性输出 **1512 个 fall 生产、seq_id 3756..5267**（seed
20260102；fall 504→2016 窗目标），与仓库捆绑 `plan_supp_v3bal.json` **逐 spec
相等**；LPT 12 worker 负载 1.97h/worker。补充实例 800 个 (room,layout)（400 房
全在库、仅 7 实例需懒解基线），分层按"该类现有覆盖数升序"循环选实例（打破
类↔房间绑定为首要目的）。

**生产**：12 worker（K%2 分卡，共享 GPU 上有他人进程 ~16GB，fast 路径不适用——
新生产全量烘焙+解析装配，CPU 为主）wall **1.1 h**（worker 1.07–1.11h，126 生产
/worker）；唯一异常 prod_04194（drjit while_loop 瞬时错误，GPU0 重跑 worker6
0.01h 补齐）。**未跑 `--plan`**（原 plan.json 未动）；prod_00000..03755 未触碰
（目录数 3756、windows 数逐位核对）。

**验收（全量扫描 1512）**：
- prod_03756..05267 目录齐备（meta.json + csi.npz + body_points/joints）；
- 形状/类型/有限性：**(300,7,4,256) c64 全过、无 NaN/Inf**（fall 事件对齐
  300 帧、每生产 1 窗）；活动分布 fall×1512；`spec_fp` chver=5、`rf` 块与
  主库一致（fc 5.5e9 / 256 / ula 4 / patch_diffuse）；
- QC 记录项：**人体入地 ×870（57.5%）**——与主库 fall 组 58.1%（293/504）同源
  同性质（fall 躺地 clip 固有 −0.09~−0.11 m，标签有效），非回归；PASS 642；
- **窗索引**：`windows/w_*.jsonl` 追加 1512 行 → 全库 24,801 行 / 去重
  **24,780 = 23,268 + 1,512**（21 行历史重复与主库相同）；**fall 窗 2016**
  达标；磁盘 +23 GB（全库 ~246 GB）。

**回传清单（bulk 通道，不进 git）**：`productions/prod_03756..05267/`（1512 目录）
+ `windows/w_*.jsonl` + `plan_supp.json` + 更新后的数据集 README。
