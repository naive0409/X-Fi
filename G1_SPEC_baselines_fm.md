# G1 交付规格：baselines_fm 基线扩产（生成机执行）

> 目的：为"环境→空室基线代理模型"（训练机，`csi_jepa/fm_baseline.py`）提供
> 足量、**无材质抖动**的 RT 空室基线监督（原 800 实例含 ±20% 逐布局材质抖动
> 且数值未落盘——抖动对代理模型是**不可恢复的标签噪声**，故新基线一律
> `mat_jitter=0`）。详见 PROJECT_LOG §13.16（D86）。

## 1. 交付物

目录 `sionna_har_dataset_v2/baselines_fm/`（**新目录，不覆盖现有 baselines/**）+ 根清单：

```
sionna_har_dataset_v2/
├── baselines_fm/
│   ├── room<r>_L<l>.npz          # 实例文件（格式同现有 baselines/*.npz）
│   │                             #   csi/csi_spec/los_csi (7,128) c64
│   │                             #   tx (3,) f64 / rx (7,3) f64
│   ├── room<r>_L<l>_paths.npz    # 可选但强烈建议（未来结构化路径工作）
│   └── ...
└── baselines_fm/manifest.json    # 清单（schema 见 §4）
```

**合计 ≥10,800 实例**，分两组：
- **(a) v2 无抖动孪生：800 实例** = 现有 v2 400 房 × 2 布局（room/layout 编号
  与现有 baselines/ 完全同集，仅 mat_jitter=0 重解）——下游 Δ(fm) 评测对照需要
- **(b) 新房间池：≥1000 房 × 10 布局 = ≥10,000 实例**——房间从 2500 库采样，
  **必须排除 v2 已用的 400 间**（训练机侧 v2 房间清单可由
  `sionna_har_dataset_v2/productions/*/meta.json` 的 room 字段导出）——
  保证代理训练房间与 v2 下游房间**零相交**（可部署声明的核心）

**数量对标说明**：参考论文 ChannelFM-GT 的 39,900 样本 = 300 房 × 每房 133 个
Rx 位置（逐接收样本计数）。本批按同一口径换算：≥10,000 实例 × 7 RX =
**≥70,000 逐接收样本（超论文 39,900）**；且房间（几何环境）多样性 ≥1000 间
vs 论文 300 间（**4 倍**）——零样本泛化最关键的轴显著更优。逐接收样本在
训练侧按逐 RX 分解计入（每个基线天然含 7 个 RX 信道）。

## 2. 求解设置（与 chver=4 现有基线逐项一致，唯一例外 mat_jitter）

| 项 | 值 |
|---|---|
| fc / 子载波 | 2.452 GHz / 128 × 312.5 kHz（bin64=DC） |
| RX | 7 个（与现有基线同候选集/同采样纪律），tx 高度与 rx 高度 U(0.8,1.6) 按布局抽 |
| max_depth / samples_per_src | 3 / 1e6 |
| los / specular / refraction | true / true / true；diffraction false |
| 漫散射 | scattering_coefficient = 0.4 |
| **mat_jitter** | **0.0（本批唯一例外——材质用 ITU 标称值，无抖动）** |
| 确定性 | 种子纪律与现有管线同款（可复现） |

实现提示：现有管线在 `har_build.py` 的基线相位已具备全部能力，新增内容只是
①房间池扩展（读新房间清单）②每房间布局数 2→4 ③`mat_jitter: 0.0`
（config `har_esp32_v2*.yaml` 加一字段即可，`apply_mat_jitter` 在 0 时应为
no-op）④输出目录重定向到 `baselines_fm/`（`baseline_path` 相应改）。
若当前 `--phase baselines` 不支持上述参数，最小改动 = 在生成机侧加一个
`--phase baselines-fm` 分支（生成机侧代码，训练机不管）。

## 3. 规模与成本

≥10,800 实例 × ~6s/实例 ≈ 18h 串行；6 分片并行 ~3h（先例：chver4 800 基线
6 分片 ~50min）。存储：npz ~10KB/实例 + paths ~50KB/实例 ≈ 800MB。

## 4. manifest.json schema

```json
{"instances": [
   {"room": 1629, "layout": 0, "file": "room1629_L0.npz",
    "tx": [x,y,z], "rx": [[...7 行...]], "mat_jitter": 0.0},
   ...]}
```
（tx/rx 也可省略——训练/下游从 npz 内读取；但 manifest 里保留便于核对房间池
不相交性。）

## 5. 验收清单（训练机将逐项核验）

- [ ] 实例数 ≥4000；房间 ≥800 且与 v2 400 间**零相交**；无重复 (room,layout)
- [ ] 全部 mat_jitter=0.0（manifest 或 run 记录可查）
- [ ] npz 键与形状：csi/csi_spec/los_csi (7,128) c64；tx (3,)；rx (7,3)
- [ ] 无 NaN/Inf；求解设置与本表一致（生成侧 run 记录）
- [ ] 训练机材质点云已覆盖全部清单房间（`data/har_env_pc_mat/`）

## 6. 明确不要做

- 不覆盖/修改现有 `baselines/`（chver=4 下游 Δ(rt) 锚点依赖它）
- 不重跑生产 CSI（productions 不动）
- 不改 `channel_version` / spec_fp 相关字段
- 不在本批加入人体（纯空室基线）

## 7. 交付方式

生成机完成后 push 数据（或按既有数据同步方式），训练机核验 §5 清单后即开跑
代理训练（`train_fm_baseline.py`，~1h）与批 1 下游矩阵。
