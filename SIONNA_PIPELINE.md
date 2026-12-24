# SIONNA_PIPELINE.md — Sionna 合成 CSI 数据集：管线手册 + 运行手册（唯一维护文档）

> 目的：用 Sionna RT 射线追踪大规模合成多场景室内 WiFi CSI 数据集，解决 DLoc 试点暴露的
> "2 栋楼 8 场景不够多样" 问题（PROJECT_LOG D53/D54：跨楼零样本 −34% 反转）。方法上复现
> **MUSE-FM**（arXiv 2509.01967，PDF 在 `paper/muse-fm.pdf`）的数据生成流程，并做 WiFi 化
> 适配。本文既是**学习文档**（Sionna 怎么用）也是**管线手册 + 运行手册**（我们怎么生成）。
>
> **本文档自包含**：原《SIONNA_HANDOFF.md》（生成机移交文档）已于 2026-11-28 并入下方
> Phase PC 节并删除，此后**只维护本文档**。给 coding agent 的话：生成机上的唯一任务是
> 搭环境 → 冒烟 → 体检 → 量产（当前 2500 场景已完成，见 §PC.0）+ 质检回传；**不要在生成机上训练
> 任何模型**（训练在训练机的 `xfi` 环境做）；所有命令都在仓库根目录（`X-Fi/`）执行；
> 开始前通读 §Phase PC 全节。管线代码行为/参数语义读 `sionna_gen/config.py`（GenConfig
> 注释）；消费层契约读 `XRF55_HAR/csi_jepa/pc_data.py` 模块 docstring；项目背景与判门读
> PROJECT_LOG §12。

---

## ⚡ Phase PC：rooms10 对齐生成管线（主线）——运行手册（2026-11-28 实测回填）

**目标对齐 `3D_dataset/dataset_10rooms`**（用户决策）：3.5GHz、**单 TX-SISO**（TX 近墙角高
2.12m，UE 单天线高 1.25m）、**UE 轨迹 480 快照 @60Hz（恒 8s 时窗）**（解析轨迹替代 Isaac
回放轨迹，`trajectory.py`：直线/折线/平滑随机游走，自由空间避障）、**可选人体遮挡**
（`human_occluder`：8 段轮廓 mesh 在场景内、逐快照 solve、yaw 跟随轨迹切向；轮廓参数与
10rooms run.json 逐值同源）、输出与 10rooms **逐键同构**（csi.npz/link_summary.csv/
run.json）+ 新增 `env_pc.npz`（mesh 表面采样静态环境点云，替代 Isaac lidar）。

### PC.0 状态一览（2026-11-28）

- **pilot 100 场景已完成并通过全套 QC**（RTX 4090×2，17 分钟；判据与实测见 §PC.3/§PC.4）
- **量产规模已定：2500 场景**（用户决策 2026-11-28，不做 5000），验证并入量产前段
  （每场景独立 + 断点安全，无需独立 pilot）——**✅ 2026-11-28 已完成并通过全套 QC**：
  0 坏场景、tau↔几何交叉 99.95% 吻合、4×sanity PASS；人体场景 529/2500（21.2%），
  其中有躯干遮挡 172 场景（32.5%）；耗时 8.2–8.8h（与 gcq 训练任务分时拖慢 ~8×，
  独占卡推算 ~3h）。磁盘 dataset 22GB（8.8MB/场景）+ scenes 337MB
- **当前生成口径**（本日多轮修复与决策后的最终形态）：房间 w,d 逐场景 U(7,15)m、h=3m；
  分房隔墙 0-2 面均匀；柱子圆柱/方柱各半；家具 80% wood；LOS/人体遮挡为几何判定标签；
  solveA 按 `rt_rx_chunk=64` 分块；env_pc 全局面积加权采样、默认不含房顶。
  **此前任何旧口径产物不可比，需重生成。**
- Phase PC 代码主体在 `3D` 分支（commit ff793c3）；2026-11-28 的 bugfix/口径变更
  （rt_runner/config/scene_generator/trajectory/sanity_check）落地后待提交固化。

### PC.1 环境搭建与自检（每步必须过，不过不要继续）

```bash
conda create -n sionna python=3.11 -y
conda run -n sionna pip install sionna-rt==2.2.0 matplotlib scipy
conda install -n sionna -c conda-forge -y "libllvm17>=17.0.6,<18"
```

**自检 ① GPU 兼容（关键）**——sionna-rt 2.2 的 CUDA 后端要求 **GPU compute capability
≥ 7.5**（Turing 及以上：RTX 20xx/T4/A100/30xx/40xx 等）。**V100 = 7.0 不支持**（会被静默
跳过）：
```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
conda run -n sionna python -c "import mitsuba as mi; mi.set_variant('cuda_ad_mono_polarized'); print('variant OK:', mi.variant())"
# 期望输出：variant OK: cuda_ad_mono_polarized
```
若报 "no compatible CUDA devices" → 这台机器不能做 GPU 生成，换机器，不要用 CPU 退路量产。

**自检 ② 求解速度**——§PC.3 冒烟跑完后看日志末行的 solve 均值：GPU 正常时单场景（极小
冒烟参数）应亚秒级；若慢 10 倍以上，`mi.variant()` 打印的八成不是 cuda_*，回自检 ①。

**遗留坑（不要重蹈）**：① 系统 `libLLVM-12` 会被 drjit 拒绝、且初始化失败曾表现为
import 无限空转（100% CPU 不报错）——装 `libllvm17` 后消失；② 训练机（V100）的冒烟命令
带 `CUDA_VISIBLE_DEVICES=""` 和 `DRJIT_LIBLLVM_PATH=...`，那是强制 CPU 的退路（慢
~10-50×，只够冒烟），**不要带到生成机**；选卡只用 `CUDA_VISIBLE_DEVICES=<N>`。

### PC.2 管线五分钟理解

```
python -m sionna_gen.build_cache  的四阶段（各阶段产物已存在即 skip，可断点续跑）：
  scenes   scene_generator：程序化房间（外壳 w,d 逐场景 U(7,15)m、h=3m；0-2 面贯通带
           门洞隔墙（1/3 场景无）+ 0-3 隔墙 + 0-2 柱子（圆柱/方柱各半）+ 0-4 家具，
           ITU 材质）→
           scenes/scene_<id>/{scene.xml, meshes/*.ply, metadata.json（含 480 快照解析
           轨迹）, human.ply}
  floorplans QC 可选（floorplan PNG，不进消费路径）
  env_pc   pointcloud_exporter：mesh 均匀表面采样 → dataset/scene_<id>/env_pc.npz
           （xyz 40960 点 + FPS 2048 + bbox）
  rt       rt_runner.rooms10：单 TX-SISO × 轨迹 480 快照 → dataset/scene_<id>/radio/
           {csi.npz, csi_<另一口径>.npz, link_summary.csv, run.json} + sidecar_pc.npz
```

| 项 | 值（默认，GenConfig 单点真相在 `sionna_gen/config.py`，yaml 可覆盖、未知键报错） |
|---|---|
| RF | 3.5GHz、256 子载波；**双口径**：narrow = 30kHz SCS（7.68MHz，10rooms 同款，主口径）+ wide ≈390.625kHz（100MHz）；**一次 solve 双写两个 csi.npz**（cir 共享） |
| 天线 | 单 TX（近墙角候选点采样、高 2.12m、iso 单天线 V 极化）→ 单 UE RX（高 1.25m） |
| 轨迹 | 480 快照 @60Hz（恒 8s 时窗），解析直线/折线/平滑随机游走（自由空间避障，名义 0.8 m/s、实际 0.29–0.84） |
| 房间尺寸 | **w,d 逐场景独立 U(7,15)m、h=3m 固定**（用户决策 2026-11-28；`room_size_range_m` 置 null 回固定 10×10 模式） |
| 材质 | 类别固定映射：地板/天花 concrete、外墙 brick、隔墙/隔断/柱子 marble、家具 wood 80%/metal 20%、人体 wood 近似 |
| 布局元素 | **0-2 面贯通带门洞隔墙**（1/3 场景无——用户决策 2026-11-28，真实环境贯通隔墙少）+ 0-3 随机朝向隔墙 + **0-2 柱子（圆柱 r 0.15-0.35m / 方柱边长 0.3-0.8m 各半）** + 0-4 家具 |
| 人体 | **默认开**（`human_occluder: true`）：8 段轮廓 mesh 注入场景、逐快照 solve、yaw 跟随轨迹切向；`--human-frac 0.2` = 按场景种子 20% 开（跨分片确定一致，见陷阱 17） |
| RT | PathSolver(deterministic=True)、max_depth=3、samples_per_src=1e6、LOS+镜面+折射开、漫射/绕射关、`rt_rx_chunk=64` 分块（陷阱 13）、seed = 3407*1000003 + scene_id |
| LOS 标签 | **几何视线判定**（2026-11-28 重定义，陷阱 5）：`los`/`los_without_human` = 视线相交测试；`los_blocked_by_human` = 人体躯干轴心穿越 |
| 点云 | 40960 表面采样点（**全局按面积加权**，逐 mesh 密度均匀）+ FPS 2048；**默认不含房顶**（`env_pc_include_ceiling=False`，对齐真实 SLAM；RT 场景天花板保留物理反射） |
| **不含 cir** | **cir 不落盘（用户决策）**：系数/时延仅在内存用于 CSI 合成与统计；逐快照信道元数据全在 `link_summary.csv` |

**产物清单**（每个场景）：
```
sionna_dataset/
├── scenes/scene_<id>/                    # 几何源（训练侧"干净几何消融"要用，勿删）
│   ├── scene.xml  meshes/*.ply  metadata.json  human.ply
├── dataset/scene_<id>/                   # ★ 消费层入口（最终交付物）
│   ├── env_pc.npz                        # xyz(40960,3) f32 / xyz_fps(2048,3) / bbox(2,3) / meta json
│   ├── sidecar_pc.npz                    # p1_stats(1,8)（逐 TX×8 频带 mean|CSI|，前 90% 快照）
│   │                                     # + p2_stats(3)（n_paths/first_delay_ns/mean_gain_db）
│   └── radio/
│       ├── csi.npz                       # 主口径（缺省 narrow）：ideal_csi(T,256)c64、
│       │                                 # estimated_csi(4,T,256)c64（SNR 0/10/20/30dB 档）、
│       │                                 # subcarrier_hz、noise_variance、nmse_db、metadata_json
│       ├── csi_wide.npz                  # 另一口径（主口径为 narrow 时；反之 csi_narrow.npz）
│       ├── link_summary.csv              # 逐快照：时间戳/ue_xyz/los/num_paths/first_path_delay_ns/
│       │                                 # sum_path_gain_db/human 位姿/los_without_human/
│       │                                 # los_blocked_by_human
│       └── run.json                      # 仿真元数据（10rooms 逐键同构 + bandwidth/human/trajectory）
├── rt_timing.csv                         # 每场景 solve/后处理耗时（成本校准用）
└── preview/                              # 仅可视化（floorplan PNG 等，不入数据集）
```

### PC.3 执行序列（按顺序，每步过了再下一步）

**① 冒烟（~1 min，产物弃置）**——极小参数（6 快照 × 50 samples、人体关、写 /tmp），
只验证代码路径；期望日志末行 `实测单场景 solve 均值 ...s`、exit=0：
```bash
CUDA_VISIBLE_DEVICES=<N> conda run -n sionna --no-capture-output \
  python -u -m sionna_gen.build_cache --config sionna_gen/smoke_rooms10.yaml --num-scenes 1
```
**② 体检（对冒烟产物）**——期望 `== sanity 完成：全部通过 ==`（自由空间斜率项在冒烟
规模下会 info 跳过，正常）；再跑人体开变体验证人体路径：
```bash
CUDA_VISIBLE_DEVICES=<N> conda run -n sionna --no-capture-output \
  python -u -m sionna_gen.sanity_check --config sionna_gen/smoke_rooms10.yaml --scene-id 0
CUDA_VISIBLE_DEVICES=<N> conda run -n sionna --no-capture-output \
  python -u -m sionna_gen.build_cache --config sionna_gen/smoke_rooms10_human.yaml --num-scenes 1
# 期望日志含 "human-blocked N"（N≥0 合法，几何判据下人体不一定挡到视线）
```
**③ pilot 100 场景（正式参数）**——✅ 2026-11-28 已完成（双卡分片 17 min，QC 全绿）：
```bash
CUDA_VISIBLE_DEVICES=0 conda run -n sionna --no-capture-output \
  python -u -m sionna_gen.build_cache --start   0 --num-scenes 50 --stages scenes env_pc rt
CUDA_VISIBLE_DEVICES=1 conda run -n sionna --no-capture-output \
  python -u -m sionna_gen.build_cache --start 50 --num-scenes 50 --stages scenes env_pc rt
```
说明：不带 `--human-frac` 时 `human_occluder` 默认全开（最重路径的成本校准场景）；
跳过 `floorplans` 阶段以避免多进程并发写 manifest.csv（它本就是 QC 可选、不在消费路径，
需要时单进程补跑 `--stages floorplans`）。

**pilot 通过判据**：sanity 全 PASS；rt_timing.csv 的 solve 均值稳定（max/min <2×）；
抽查 csi.npz 的 nmse_db ≈ [0,−10,−20,−30]；抽场景确认 `link_summary.csv` 行数=480 且
LOS 标签与 metadata 几何一致（los 恒 0 合法——TX 与轨迹被隔墙分隔的锁孔场景；
几何判定法见陷阱 5）。

**④ 批量 2500 场景（多卡分片；断点安全，中断直接重跑同命令续传）**：
```bash
# 量产配置（2026-11-28 用户决策）：2500 场景；--human-frac 0.25 是刻意选择——
# 人体分带判据（陷阱 17）下 2500 连号在 0.2 时只有 16% 人体场景，0.25 恰好给出 ~21%。
# 各卡 range 不相交；同一场景 id 在任何分片/重跑下人体开关都相同。
# 某卡被其他任务占用显存时，可在该分片加 yaml 覆盖 rt_rx_chunk（如 16）缩小脚印，
# 分块大小不影响逐 RX 结果。
CUDA_VISIBLE_DEVICES=0 conda run -n sionna --no-capture-output \
  python -u -m sionna_gen.build_cache --start    0 --num-scenes 1250 --human-frac 0.25 \
  --stages scenes env_pc rt
CUDA_VISIBLE_DEVICES=1 conda run -n sionna --no-capture-output \
  python -u -m sionna_gen.build_cache --start 1250 --num-scenes 1250 --human-frac 0.25 \
  --config <该卡显存吃紧时的覆盖yaml> \
  --stages scenes env_pc rt
# 窄带兼容子集无需单独跑（双口径默认同 solve 双写）
# 验证不再单独跑 pilot：前 ~20 个场景出来即做 sanity + QC 把关（每场景独立，
# 有问题止损成本只有几分钟），通过后任其跑完。
```
**⑤ 批量 QC（生成完做一次全量体检扫描）**：
```bash
conda run -n sionna python - <<'EOF'
# 全量轻量 QC：逐场景检查产物齐全 + 行数 + NaN + nmse 口径（不重新 solve）
import glob, json, os
import numpy as np
bad = []
dirs = sorted(glob.glob('sionna_dataset/dataset/scene_*'))
for d in dirs:
    r = os.path.join(d, 'radio')
    try:
        need = ['csi.npz', 'link_summary.csv', 'run.json']
        if any(not os.path.exists(os.path.join(r, f)) for f in need) \
           or not os.path.exists(os.path.join(d, 'env_pc.npz')) \
           or not os.path.exists(os.path.join(d, 'sidecar_pc.npz')):
            bad.append((d, 'missing')); continue
        with np.load(os.path.join(r, 'csi.npz')) as f:
            assert np.isfinite(f['estimated_csi']).all()
            assert f['estimated_csi'].shape[1:] == (480, 256)
        with open(os.path.join(r, 'link_summary.csv')) as f:
            assert sum(1 for _ in f) - 1 == 480
    except Exception as e:
        bad.append((d, repr(e)[:80]))
print(f'{len(dirs)} scenes checked, {len(bad)} bad')
for b in bad[:20]:
    print(' BAD:', b)
EOF
```

### PC.4 成本（pilot 100 实测回填 @4090×2，2026-11-28）

| 项 | 估算 | 实测 |
|---|---|---|
| scenes 阶段（CPU） | 秒级/场景 | ~1s/场景 |
| env_pc 阶段（CPU） | ~10s/场景 | ~1–2s/场景 |
| rt solveA（人体关） | pilot 实测 | **1.08±0.10s**（480RX 分块 8×64@1e6；max/min 1.5x） |
| rt 人体场景（+480 次逐快照 solve） | 估 5–15 min/场景 @GPU | **实测 ≈16.2±1.0s（human-loop+post）；单场景全程 ≈21s，100 场景双卡 17min**（原估算高估 ~20×） |
| 磁盘 | ~6–10 MB/场景 → 1000 ≈ 6–10GB，5000 ≈ 30–50GB | dataset ≈9MB/场景 + 几何 ≈0.16MB/场景（区间内） |

推算：**独占卡 ≈3h/1000 场景**（2500 实测 8.2–8.8h 是与外部 GPU 任务分时的拖慢值，
数据质量不受影响）。调参入口（`--config <yaml>` 覆盖
GenConfig，未知键报错）：`samples_per_src`（默认 1e6）、`rt_rx_chunk`（solveA 分块，
显存吃紧调小）、`n_snapshots`（480）、`traj_speed_m_s`、`pc_full_points/pc_fps_points`、
`out_root`。**正式库保持默认值**，与 10rooms 口径可比。
GPU 利用率低（峰值偶到 50%、常态 <10%）是该负载的正常形态：短促 GPU solve 与 CPU 段
（逐快照 XML 写盘/mitsuba 解析/drjit 读回同步/numpy 合成/写盘）交替；~14GB 常驻显存是
Dr.Jit 分配缓存，不代表持续计算。

### PC.5 已知事实与陷阱（合并清单，务必读完；标"已修复"的为 2026-11-28 落地）

环境/后端：
1. **GPU 计算能力 ≥7.5**：V100（7.0）被静默跳过 → 自检 ① 必须先过。
2. **LLVM**：drjit 需要 `libllvm17`（15 编不了 fmaximum 指令；12 被拒）。缺 LLVM 时
   症状可能是 import 无限空转而非报错——先装再排障。
3. **conda run 缓冲**：始终用 `--no-capture-output` + `python -u`，否则 tqdm/日志看不到
   实时进度。

数据口径（用户决策，勿擅改）：
4. **cir 不落盘**（2026-11-27）：csi 来自频域合成（内存系数），link_summary 是逐快照
   标量元数据——两者数值"对不上"是正常的，本就是两路。
5. **LOS/人体遮挡标签为几何判定**（2026-11-28 重定义）：`los`/`los_without_human` =
   2D 线段-凸多边形精确相交 + z 区间重叠（家具 ≤0.9m、门楣 ≥2.1m 按高度天然排除，只有
   贯通全高的隔墙/隔断/圆柱参与）；`los_blocked_by_human` = 视线穿过人体躯干核心
   （`human_sight_core_frac` × min(横向,前后)半径——10rooms 口径 UE 本体在人体轮廓内
   （0.14m 旁偏 < 肩宽 0.21m），"线段触及人体"会误判全部视线）。旧实现 min-tau≈d/c
   （2ns 容差）会把穿墙折射（墙附加时延 ~0.4ns）与掠射反射误标 LOS，pilot 实测 37%。
   link_summary 三列同名同构，语义以此为准。
6. **人体实现**：sionna-rt 2.2 的 `paths.interactions` 只给物体索引（不给路径折点坐标），
   人体遮挡 = **场景内 mesh 逐快照 solve**（人体开时该场景 solve 成本 ≈ 1+480 次）。
   `run.json` 的 `human_blockage.blocked_snapshots` 与 link_summary 的
   `los_blocked_by_human` 列是遮挡是否生效的第一判据。
7. **多普勒**：`path_doppler_hz` 不在本数据集口径里（到达向不可得），link_summary 无此
   列，run.json 有说明——不要"补"。
8. **normalize_delays=False** 才保留绝对到达相位（TOF 信息）；True 只留相对时延。
9. **子载波频点自己构造**（居中式 f_k = fc + (k−(n−1)/2)·Δf）；**天线间距单位是波长**
   （0.5 = 半波长）；**材质 thickness 与几何厚度一致**（0.1m），否则折射损耗口径错。

管线行为：
10. **确定性**：PathSolver `deterministic=True` + 每场景独立 seed；同 scene_id 重跑产物
    逐位一致；各阶段产物已存在即 skip，`--overwrite` 才强制重做，断点续跑安全。
11. **PlanarArray 必须关键字传参**（位置参数会 TypeError）。
12. **`--bandwidth` 只切主口径**，另一口径自动同 solve 写出（勿改 cfg.delta_f_hz 来
    "切换"，会污染另一口径——已修复为 preset 查表，但别绕过）。
13. **solveA 显存 ∝ rx 数 × samples_per_src**（480 全批量 @1e6 在 24GB 卡实测 OOM）：
    按 `rt_rx_chunk`（默认 64）分块，deterministic+seed 下分块与全批量**逐位等价**
    （冒烟 bitwise 校验过）；块内逐 chunk 先 `_truncate` 到 26 槽再拼接。
14. **人体 solve 必须传含人体 mesh 的场景对象**（曾因闭包误用无人体场景致 blocked 恒 0、
    人体场景 CSI 与人体关逐位相同——已修复 `_solve(sc_i, 1)` 并以 5 场景验证）。
15. **人体内联 bsdf id 必须唯一**（曾与场景 wood 家具重名 → Mitsuba duplicate ID 崩溃；
    已修复：id 加 `_human` 后缀）。
16. **已修复的历史口径 bug**：家具材质比例曾反转（79% metal，文档口径 80% wood）；
    折线轨迹顶点曾恒 3（现为 3-4 顶点 = 2-3 段）。**旧代码生成的场景几何/CSI 与现版
    不可比，需重生成。**
17. **human-frac 按 scene id 分带**：判据 `(seed % 1000) < frac*1000` 且
    `seed = 3407*1000003 + id` → id 0-778 全关、779-979 全开（每 1000 连号恰 20%）。
    按 1000 一片分片时占比正确；取任意连续子集时人体占比可能是 0% 或 100%。
18. **房间尺寸（2026-11-28 用户决策）**：`room_size_range_m = (7.0, 15.0)`——w,d 逐场景
    独立 U(7,15)m、h 固定 3m（yaml 置 null 可回固定 10×10 模式）。
19. **配方二轮修订（2026-11-28 用户决策，目检驱动）**：分房隔墙 0-2 面均匀（1/3 场景
    无隔墙——真实环境贯通隔墙少）；柱子 = 圆柱（r 0.15-0.35m）/方柱（边长 0.3-0.8m
    独立采样）各 50%；**env_pc 点云改为全局按面积加权采样**（旧版逐 mesh 等额使门楣
    等小面片密度虚高 ~24×——目检发现，逐 mesh 复核已验证修复）；**点云默认不含房顶**
    （`env_pc_include_ceiling=False` 对齐真实 SLAM；RT 场景天花板保留物理反射）。

数据集纪律（沿用旧 §8，仍有效）：
20. **PNG 是数据集资产、张量是派生**——不要把张量当数据集 floorplan（rooms10 布局中
    floorplan 仅 QC 可选）。
21. **Radio Map 仅可视化**（用户约定），不要写进数据集或喂模型。
22. **划分纪律**：同一场景的样本永不跨 train/test（合成数据重演 D53"相邻样本跨 split"
    教训没有借口）。

### PC.6 交付回传

生成 + QC 全部通过后，回传训练机：

```bash
# ① 必交付：dataset 层（消费层入口）+ rt_timing.csv
tar czf sionna_dataset.tar.gz -C sionna_dataset dataset rt_timing.csv
# ② 建议一并交付：scenes/（几何源——训练侧"干净几何 vs 传感几何"消融要用）
tar czf sionna_scenes.tar.gz -C sionna_dataset scenes
# ③ 校验：文件数与字节数清单
find sionna_dataset/dataset -name '*.npz' | wc -l    # 期望 = 场景数 × 4（env_pc+sidecar+csi×2 口径）
find sionna_dataset/dataset -name 'link_summary.csv' | wc -l   # 期望 = 场景数
du -sh sionna_dataset/*
```

训练机消费方式：`pc_csi_pretrain.py --sionna-root <解压路径>/dataset`（与 rooms10 数据
混合或单独训练均可；消费层只读 `csi.npz + link_summary.csv + sidecar_pc.npz +
env_pc.npz`，契约见 `XRF55_HAR/csi_jepa/pc_data.py`）。

**回报内容**：pilot/正式的 rt_timing.csv 均值、QC 的 bad 场景清单（应为 0）、最终场景数、
人体场景占比（`grep -l human_blockage dataset/*/radio/run.json | wc -l`）。

---

## 0. 速览（deprecated DLoc 布局速览，仅留档；主线见 §Phase PC）

| 项 | 值 |
|---|---|
| 生成环境 | 独立 conda env `sionna`（python 3.11 + `sionna-rt==2.2.0`），**xfi 环境不动** |
| 训练环境 | `xfi`（读缓存即可；缓存是纯 numpy 文件） |
| 场景配方 | MUSE-FM：10×10×3m、concrete 地板、brick 外墙、0-3 随机隔墙 + 0-2 圆柱（marble）；扩展：1-2 面分房隔墙（带门洞）+ 0-4 家具 |
| RF 配置 | WiFi 化：2.412 GHz、234 子载波 ×156.25 kHz ≈36.6 MHz（Nexmon/DLoc tone 结构，config 可换） |
| 天线 | AP = TX，2×2 UPA（4 天线，iso）；UE = RX 单天线 iso，高 1m；AP 高 2.5m，每场景 1-4 个 |
| 规模 | 每场景 50 个 UE（= MUSE-FM 每场景样本数）；pilot 100 场景，目标 2600 场景 |
| floorplan | **数据集里只有 PNG**（FLOORPLAN_SPEC 标准）；4 通道张量是从 PNG 派生的预处理 |
| 缓存格式 | 与 `data/dloc_cache` 逐位同构 → 现有 csi_jepa 预训练/下游代码直接消费 |
| GPU | 全程 GPU（Mitsuba/Dr.Jit CUDA）；估算见 §7，pilot 实测校准 |

---

## 1. 背景与 MUSE-FM 对照

MUSE-FM 用 Blender 人工建模 + Sionna 射追造了 2600 个室内场景 × 50 样本（13 万条），按
**场景**划分 2000/300/300。它的场景建模规范（论文 §IV-A-1）：

- 统一尺寸 **10m × 10m × 3m**；地板 concrete、墙 brick
- 房间内随机 **0-3 面内部 marble 隔墙**（长度与 3D 方向随机）+ **0-2 根 marble 圆柱**
- **BS 随机置于 (±4.75, ±4.75, 2.5m)**；UE 随机分布、高 1m；每场景 K=4 用户
- 模型输入 "scene graph"：俯视图离散化 **100×100 矩阵**（0=开放空间，2=BS 位置）
- 系统参数（Table II）：28 GHz、48 子载波 @1.8 kHz、BS 16×4 UPA、UE 单天线

**我们的替换**（均已获用户确认）：

| 维度 | MUSE-FM | 我们 |
|---|---|---|
| 频段 | 28 GHz mmWave | **3.5 GHz**（Phase PC rooms10 口径；旧 DLoc 布局为 2.4 GHz ISM） |
| 子载波 | 48 @1.8kHz | **256 @30kHz**（10rooms 同款主口径 + 100MHz wide 副口径） |
| 天线 | BS 16×4 UPA | **单 TX-SISO**（TX 高 2.12m，UE 高 1.25m） |
| 场景 | Blender 单间 | **程序化**（无需 Blender）：外壳 w,d∈U(7,15)m/h=3m + 1-2 面贯通带门洞隔墙 + 0-3 隔墙 + 0-2 圆柱 + 0-4 家具 |
| UE | 每场景 50 静态点 | **480 快照轨迹 @60Hz**（直线/折线/平滑随机游走） |
| 划分 | 按场景 2000/300/300 | 同纪律：场景级划分（`interp` / `loso`） |

---

## 2. 环境安装（背景阅读；执行以 §PC.1 的自检序列为准）

```bash
conda create -n sionna python=3.11 -y
conda run -n sionna pip install sionna-rt==2.2.0 matplotlib scipy
conda run -n sionna python -c "import sionna.rt; print(sionna.rt.__version__)"   # → 2.2.0
```

- `sionna-rt` 依赖 `mitsuba==3.9.1`、`drjit==1.5.0`、`numpy>=1.26`、`scipy>=1.14.1`，
  **自身不依赖 torch**（主包 `sionna` 才依赖 torch≥2.9.1——不要装主包，以免动 xfi）。
- import 时自动选 GPU variant `cuda_ad_mono_polarized`；无 GPU 时退回 LLVM CPU（慢）。
- 先 `pip install --dry-run sionna-rt==2.2.0` 看依赖解析再实装。
- 独立 env `sionna` 是用户 2026-11-13 新授权（此前约定只建 xfi；生成/训练环境分离）。

---

## 3. Sionna RT 六步工作流（学习核心）

Sionna = NVIDIA 的通信系统仿真库；`sionna-rt` 是其射追分包，建在 Mitsuba 3（渲染器）+
Dr.Jit（向量化自动微分）上，**路径求解、场计算、频响全部编译成 CUDA kernel 在 GPU 跑**。

### 3.1 场景 = Mitsuba XML + PLY

- 场景文件是 Mitsuba 3 XML，shape 用 `<shape type="ply">` 引用网格；材质是 `<bsdf>`。
- Sionna 约定：材质 id 写成 `mat-itu_concrete` / `itu_brick` 等，加载时 `process_xml`
  自动转成 ITU-R P.2040-4 射频材质（εr/σ 随频率自动更新）；
  或显式 `<bsdf type="itu-radio-material">`。18 种 ITU 材质：concrete/brick/marble/
  wood/metal/glass/plasterboard/...（默认板厚 0.1m）。
- 单位：**米**；Z 轴向上。薄墙假设：墙建模为单面几何 + 材质 `thickness` 承担穿透
  （refraction）；我们的墙盒厚度 = 材质 thickness = 0.1m，口径一致。
- 参考实例：`sionna-rt/src/sionna/rt/scenes/floor_wall/floor_wall.xml`。

### 3.2 六步（API 均已对 sionna-rt 2.2.0 源码核实）

```python
import mitsuba as mi
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

# (1) 加载场景
scene = load_scene('scene.xml')

# (2) 频率（ITU 材质 εr/σ 自动随动）
scene.frequency = 2.412e9

# (3) 天线阵（间距单位 = 波长倍数；pattern: iso|dipole|tr38901；pol: V|H|VH|cross）
scene.tx_array = PlanarArray(num_rows=2, num_cols=2, vertical_spacing=0.5,
                             horizontal_spacing=0.5, pattern='iso', polarization='V')
scene.rx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=0.5,
                             horizontal_spacing=0.5, pattern='iso', polarization='V')

# (4) 收发机（一次可加多个；求解器算所有 TX-RX 对；位置米、Z 向上）
for i, ap in enumerate(aps):
    scene.add(Transmitter(name=f'ap{i}', position=mi.Point3f(ap.x, ap.y, ap.z)))
for i, ue in enumerate(ues):
    scene.add(Receiver(name=f'ue{i}', position=mi.Point3f(ue.x, ue.y, 1.0)))

# (5) 路径求解（LOS/镜面反射/折射/绕射可独立开关；批量生成必须 deterministic=True）
solver = PathSolver(deterministic=True)
paths = solver(scene, max_depth=3, samples_per_src=1_000_000,
               los=True, specular_reflection=True, refraction=True,
               diffraction=False, synthetic_array=True, seed=42)

# (6) CSI：每子载波频响 H(f)=Σ a_i^b e^{-j2πfτ_i}
#    shape [num_rx, num_rx_ant, num_tx, num_tx_ant, num_time_steps, num_frequencies]
freqs = 2.412e9 + (np.arange(234) - 116.5) * 156.25e3
h_re, h_im = paths.cfr(frequencies=freqs, normalize_delays=False, out_type='numpy')
```

补充 API：
- `paths.cir(normalize_delays=..., out_type=...)` → 基带 CIR `(a, τ)`（τ 秒）；
  `paths.a / paths.tau / paths.doppler / paths.interactions`（逐路径交互类型，调试用）
- `RadioMapSolver()(scene, cell_size=(0.25,0.25), samples_per_tx=...,
  max_depth=...)` → `rm.path_gain`（每 TX 一张功率面图）。**仅可视化诊断，
  不进数据集、不做模型输入**（用户约定）。

### 3.3 官方教程（`sionna-rt/doc/source/tutorials.rst`）

Introduction（入门必读）/ Scene-Edit（改场景）/ Diffraction / Mobility / Radio-Maps /
Scattering / RCS。跑教程需要 jupyter：`conda run -n sionna pip install jupyter`。

---

## 4. 我们的管线（deprecated DLoc 布局，留档；rooms10 主线见 §Phase PC）

### 4.1 目录与数据流（deprecated）

```
sionna_gen/                     生成管线（sionna env 运行）
  config.py                     全部参数（GenConfig；yaml 逐键覆盖）
  scene_generator.py            场景 -> scene_<id>/{scene.xml, meshes/*.ply, metadata.json}
  floorplan_renderer.py         几何 -> FLOORPLAN_SPEC 标准 PNG（数据集资产）+ manifest.csv
  make_tensors.py               PNG -> tensors/scene_<id>.npz（预处理，非数据集资产）
  rt_runner.py                  GPU 射追 -> cache/CSI_*.npy + sidecar_*.npz（dloc 同构）
  build_cache.py                编排器（四阶段，断点续跑）
  sanity_check.py               单场景体检（pilot 前必过）

sionna_dataset/                 生成产物（仓库根；建议 .gitignore）
  scenes/scene_<id>/            场景源文件
  floorplan/SIONNA/scene_<id>/scene_<id>_ap<k>.png   # 数据集 floorplan（唯一形式）
  floorplan/SIONNA/manifest.csv                       # FLOORPLAN_SPEC §6 字段
  tensors/scene_<id>.npz        occ/unk/sdf (160,320) + ap 坐标（PNG 派生）
  cache/CSI_scene_<id>.npy      (50, 32, 234) float32 —— 与 dloc_cache 逐位同构
  cache/sidecar_scene_<id>.npz  labels/ap_centroids/valid_ap/n_ap/p1_stats
  preview/                      诊断图（radio map 等，不入数据集）
  rt_timing.csv                 实测耗时（校准 §7）

XRF55_HAR/csi_jepa/sionna_data.py   训练侧消费（xfi env；SionnaCorpus/SionnaRasterProvider）
XRF55_HAR/configs/sionna_jepa_fp.yaml        预训练主配置（raster）
XRF55_HAR/configs/sionna_jepa_fp_none.yaml   CSI-only 对照
```

数据流：**几何（scene_generator）→ PNG（renderer，数据集资产）→ 张量（make_tensors，
PNG 派生）+ CSI（rt_runner，几何→GPU 射追）→ 训练（csi_jepa 读 cache+tensors）**。
注意张量与 CSI 的几何来源不同（PNG vs scene.xml）但同源同坐标约定；renderer↔tensors
之间有**精确可逆**的采样映射（8/5 整数运算），零失配（sanity_check 可验证）。

### 4.2 命令（deprecated）

```bash
cd /home/ubuntu/users/wr/dev/X-Fi          # 仓库根（产物生成在 ./sionna_dataset）
nvidia-smi                                  # GPU 任务前检查

# 第 0 步：单场景体检（生成 + 渲染 + 射追 + 检查全跑一遍，~1 min）
conda run -n sionna python -m sionna_gen.sanity_check --radio-map \
    --compare-dloc data/dloc_cache

# 第 1 步：pilot 100 场景（四阶段全跑，估 5-20 min，见 §7）
conda run -n sionna python -m sionna_gen.build_cache --num-scenes 100

# 第 2 步：扩量到 2600 场景（pilot 通过后）
conda run -n sionna python -m sionna_gen.build_cache --start 100 --num-scenes 2500
```

断点续跑：各阶段产物已存在即 skip；`--overwrite` 强制重做；`--stages scenes floorplans`
可只跑 CPU 阶段。多 GPU：按 `--start/--num-scenes` 分片起多个进程（每卡一个）。

### 4.3 场景配方的随机化明细（deprecated DLoc 布局）

| 元素 | 数量 | 随机量 |
|---|---|---|
| 外壳 | 1 | 尺寸默认 10×10×3m（config 可改）；floor concrete / 外墙 brick / 顶 concrete |
| 分房隔墙 | 1-2 | 轴对齐、位置 ∈[0.3,0.7]×边长；每墙 1-2 个门洞（宽 0.9m、高 2.1m，墙拆段+门楣） |
| 追加隔墙 | 0-3 | marble、长 1.5-4m、朝向任意角、贯通全高（MUSE-FM 配方） |
| 圆柱 | 0-2 | marble、半径 0.15-0.35m、贯通全高（MUSE-FM 配方） |
| 家具 | 0-4 | wood(80%)/metal、footprint 0.4-1.2×0.4-2.0m、高 0.5-0.9m |
| AP | 1-4（偏 4） | 近墙候选点（4 角+4 墙中点内缩 0.5m），两两距离 ≥ min(3m, 短边/3)，高 2.5m |
| UE | 50 | 开放空间拒绝采样（避障碍外扩 0.15m、外墙 0.2m），高 1m |
| 种子 | — | `seed = seed_base*1000003 + scene_id`（几何/布置/RT 同源确定性） |

放置纪律：追加物"先验 footprint、后提交"（被拒候选不留孤儿 mesh）；40 次放不下则少一件。

### 4.4 floorplan（数据集资产）规范（deprecated；rooms10 中仅 QC 可选）

逐条执行 `floorplan_dataset/FLOORPLAN_SPEC.md`：SCALE 16px/m、画布 1024×464（64×29m 全局，
与 DLoc 同框）、内容左下角锚定 MARGIN=1m、语义调色板（free #ffffff / occ #1a1a1a /
unknown #c9c9cf、网格 #d9d9de 只画自由区、AP 红点 #dc2626 Ø0.5m 白描边）、**一图一 AP**
、PNG 内嵌 metadata + `manifest.csv`（§6 字段全）。门楣（z≥2.1m）不画——floorplan 是
1m 高接收视角的障碍图。`world_origin` 恒 (-1,-1)。

张量（预处理，非资产）：PNG → 精确逆采样 native 0.1m → ch1 occ（0.2m max-pool）/
ch2 SDF（native EDT、tanh(sdf/1m) mean-pool）/ ch3 unknown（画布补白 + >1m 启发式）/
ch4 AP 高斯（σ=0.5m，训练侧加载时按坐标现算）。数学与 `csi_jepa/floorplan.py` 的
DLocRasterBuilder 同款，张量形状 (160,320) 与 DLoc 完全一致 → SceneEncoder 可直接换语料。

### 4.5 缓存格式（与 dloc_cache 逐位同构，deprecated）

| 项 | 值 |
|---|---|
| `CSI_scene_<id>.npy` | (50, 32, 234) float32；每 AP 8 行 = [ant0_re, ant0_im, ..., ant3_im]（2×2 UPA）；AP 不足 4 补零 |
| `sidecar_scene_<id>.npz` | labels (50,2) 米；n_ap；valid_ap (4,)；ap_centroids (4,2) 米；p1_stats (4,9)（前 90% 样本统计，零泄漏纪律同 DLoc） |
| 子载波频点 | f_k = 2.412GHz + (k − 116.5)×156.25kHz |
| 相位口径 | `normalize_delays=False`：保留绝对到达相位（TOF 信息，对齐真实 WiFi CSI）；config 可 A/B |

---

## 5. GPU 加速

- **默认就是 GPU**：Mitsuba/Dr.Jit 把路径生成、场计算、cfr 编译成 CUDA kernel；
  CPU 只承担场景文件生成、PNG 光栅化和落盘。
- 验证：脚本打印 `mitsuba variant`，`cuda_ad_mono_polarized` = GPU 生效。
- 并行：单场景内多 UE/快照已批处理（rooms10：solveA 分块批 + 人体逐快照）；场景间按
  GPU 分片（`--start/--num-scenes`）近线性加速。
- 路径数上不去/太慢的旋钮：`samples_per_src`（默认 1e6）、`max_depth`（默认 3）、
  `diffraction`（默认关——开一阶绕射耗时 ×3-10，留作对照实验）、`rt_rx_chunk`
  （solveA 分块，显存吃紧调小）。

---

## 6. 存储预算（deprecated DLoc 估算；rooms10 实测见 §PC.4）

每样本 32×234×4B ≈ 75KB；50 样本/场景 ≈ 3.75MB；**2600 场景 ≈ 10GB CSI**，
张量 ~0.6MB/场景（compressed ≈1.6GB 总），场景 XML+PLY ~1MB/场景。pilot 100 场景 <0.5GB。
磁盘紧张时把 `sionna_dataset` 放大容量盘并软链回仓库根（不 move 原始数据的约定不变，
这是新产物）。

---

## 7. 时间估算（deprecated DLoc 布局估算；rooms10 实测见 §PC.4）

| 阶段 | 设备 | 单场景 | pilot 100 | full 2600 |
|---|---|---|---|---|
| 场景生成（XML+PLY） | CPU | <1s | ~1min | ~30min |
| floorplan PNG + 张量 | CPU | <1s | ~2min | ~45min |
| RT solve（无绕射，depth 3） | GPU | ~1-3s | ~3-5min | ~1-2.5h |
| RT solve（+一阶绕射） | GPU | ~3-10s | ~8-17min | ~3-8h |
| cfr + 写缓存 | GPU+盘 | <0.5s | ~1min | ~20min |

sanity_check 会打印单场景实测并外推 pilot 耗时——把实测值回填到本表。

---

## 8. 常见坑（DLoc 时期清单，留档；主线陷阱以 §PC.5 为准）

1. **确定性**：PathSolver 默认非确定（固定 seed 也不保）；批量生成必须 `deterministic=True`。
2. **单位与轴向**：米；Z 向上；PNG/张量 **行 0 = y_max**（DLoc 掩码同约定）。
3. **薄墙模型**：墙=单面几何+材质 thickness（穿透/折射按 slab 算）；墙盒厚=thickness=0.1m。
4. **normalize_delays**：False 才保留绝对 TOF 相位（对齐真实 CSI）；True 只留相对时延。
5. **天线间距单位是波长**（0.5 = half-wavelength），不是米。
6. **子载波频点自己构造**（RT 只给 CIR/CFR 接口）：居中口径 f_k = fc + (k−(n−1)/2)·Δf。
7. **材质 thickness 与几何厚度一致**，否则折射损耗口径错。
8. **PNG 是数据集资产、张量是派生**——不要把张量当数据集 floorplan（用户约定）。
9. **Radio Map 仅可视化**（用户约定），不要写进数据集或喂模型。
10. **划分纪律**：同一场景的样本永不跨 train/test（合成数据重演 D53 的"相邻样本跨 split"
    教训没有借口——UE 虽 iid，仍按场景或按场景内固定 seed 切）。

---

## 9. 训练侧接入（deprecated DLoc 接入方式，留档）

> Phase PC 主线的训练侧消费 = `csi_jepa/pc_data.py`（PCSceneCorpus/PCDataset，
> rooms10 与 sionna 两库同构目录一套代码；CSI 统一 (T,2,256) re/im；
> interp/loso 划分），见 PROJECT_LOG §12.3。

`csi_jepa/sionna_data.py` 提供与 DLoc 接口对齐的 `SionnaCorpus`（动态场景数；
`interp` / `holdout_scenes` 划分）与 `SionnaRasterProvider`（PNG 派生张量惰性加载 +
AP 高斯现算，接口同 `DLocRasterBuilder`）；Dataset/collate 直接复用 dloc_data（缓存同构）。

待合并后对 `dloc_csi_pretrain_fp.py` / `dloc_csi_downstream_fp.py` 施加的接入 diff
（示意，语料与栅格构造处各一处）：

```python
from csi_jepa.sionna_data import corpus_factory, SionnaRasterProvider

# 语料（原: corpus = DLocCorpus(cfg['data']['cache_root'])）
corpus = corpus_factory(cfg['data'])

# 栅格（原: builder = DLocRasterBuilder(scen_all, canvas=...); raster_gpu = np.stack(
#          [builder.build(sc, side[sc][...], ...)] ...)）
if cfg['data'].get('corpus') == 'sionna':
    builder = SionnaRasterProvider(cfg['data']['tensors_root'], corpus.scenarios)
    raster_gpu = torch.from_numpy(np.stack([builder.build(sc)
                                            for sc in scen_all])).float().to(device)
else:
    builder = DLocRasterBuilder(scen_all, canvas=model_cfg.get('canvas', 'global'))
    raster_gpu = torch.from_numpy(np.stack([
        builder.build(sc, side[sc]['ap_centroids'], side[sc]['valid_ap'])
        for sc in scen_all])).float().to(device)
```

预训练命令（pilot 通过后；先 nvidia-smi）：

```bash
cd XRF55_HAR
CUDA_VISIBLE_DEVICES=0 conda run -n xfi python dloc_csi_pretrain_fp.py \
    --config configs/sionna_jepa_fp.yaml --run-name SI_raster_interp
CUDA_VISIBLE_DEVICES=0 conda run -n xfi python dloc_csi_pretrain_fp.py \
    --config configs/sionna_jepa_fp_none.yaml --run-name SI_none_interp
```

Pilot 训练 gate（预期信号）：合成数据 interp 划分上 `fp_scratch` probe 的 mean err 随
label-fraction 10%→100% 单调下降（定位有信号）；`holdout_scenes` 划分上
raster vs none 的零样本差距 = "几何先验在多场景下是否可迁移"的直接读数——这正是
本数据集存在的科学问题。

---

## 10. 决策点与待办

- [x] 用户：建 env `sionna` + 实装 `sionna-rt==2.2.0`（生成机 4090×2，2026-11-28 就绪）
- [x] sanity_check 通过（pilot v4：4/4 场景全 PASS，NMSE/轨迹/标签全绿）
- [x] pilot 100 场景（2026-11-28 完成，双卡 17 min，全套 QC 通过，实测回填 §PC.4）
- [x] 批量 2500 场景完成（2026-11-28：GPU0 0–1249 chunk64 / GPU1 1250–2499 chunk16，
      全套 QC 通过，见 §PC.0）
- [ ] Phase PC bugfix/口径变更 + 2500 数据提交 git 固化（代码 + 本文档）
- [ ] Phase PC bugfix/口径变更提交 git 固化（rt_runner/config/scene_generator/
      trajectory/sanity_check + 本文档）
- [ ] PROJECT_LOG §12 誊录（生成机实测 + bug 修复清单 + pilot 记录）
- [ ] floorplan QC PNG 补渲染（可选，单进程 `--stages floorplans`）
- [ ] 训练机侧：pilot 数据回传后 pc_csi_pretrain 冒烟（§PC.6 消费方式）

## 11. 运行记录

| 日期 | 事项 | 结果 |
|---|---|---|
| 2026-11-13 | plan 批准：Sionna 合成数据集（MUSE-FM 方法复现 + WiFi 化）；用户决策：独立 env `sionna`、floorplan 只能是 PNG、Radio Map 仅可视化、维护本文档 | sionna_gen/ 管线 + 训练侧 sionna_data.py + 本文档落地 |
| 2026-11-27 | Phase PC 转向 rooms10 对齐（PROJECT_LOG §12）；训练机 V100 无兼容 GPU，CPU llvm 冒烟 5s/场景全链路通过 | 布局切换 + 轨迹/人体/点云/双带宽落地 |
| 2026-11-28 | 生成机（4090×2）pilot 执行：修复 6 个 bug——①solveA 480RX 全批量 OOM→`rt_rx_chunk=64` 分块（bitwise 等价验证）②人体 solve 闭包误用无人体场景（blocked 恒 0）③家具材质 wood/metal 比例反转（79% metal→80% wood）④人体内联 bsdf 与 wood 家具重名 duplicate ID 崩溃 ⑤折线顶点恒 3（→3-4）⑥几何相交 `_seg_poly_t` 裁剪上下界写反；LOS 改几何判定（旧 min-tau 2ns 法 37% 误标穿墙/掠射反射）| pilot v4 100 场景 17min，全套 QC 绿（0 坏场景、独立对拍 0 不一致、tau 交叉 100% 吻合、4×sanity PASS），实测回填 §PC.4 |
| 2026-11-28 | 房间尺寸多样性（用户决策）：w,d 逐场景 U(7,15)m、h=3m 固定；500 场景元数据审计（尺寸均匀、小房间轨迹不退化）| 旧 10×10 固定尺寸产物清除重生成 |
| 2026-11-28 | 配方二轮修订（用户目检驱动）：分房隔墙 0-2 面均匀、柱子圆柱/方柱各半（方柱边长 0.3-0.8m）、env_pc 全局按面积加权采样（修复逐 mesh 等额导致的门楣密度虚高 ~24×）、点云默认不含房顶 | 500 场景审计（无隔墙 33%、方柱/圆柱 249/225）+ 逐 mesh 密度复核全 ≈ 均值；pilot v5 重生成 |
| 2026-11-28 | **量产 2500 场景完成**（用户定规模；GPU0 0-1249 chunk64 / GPU1 1250-2499 chunk16——GPU1 与其他用户训练任务共享分时） | 8.2-8.8h（分时拖慢 ~8×，独占卡 ~3h）；全套 QC 绿：0 坏场景、tau 交叉 99.95%、4×sanity PASS、人体 529/2500（21.2%，有遮挡 172）、几何 LOS 中位 64%、零路径>30% 场景 188、dataset 22GB（8.8MB/场景）|
| 2026-11-28 | SIONNA_HANDOFF.md 并入本文档（§Phase PC）后删除；此后唯一维护本文档 | — |

---

## ⚡ Phase HAR：人体感知 CSI 语料（2026-12-04 交付）

### HAR.0 概要

独立于 2500 定位语料的**HAR 感知语料**（`sionna_har_dataset/`），支持 HAR/PC/PI 三类
感知任务。基于 Isaac Sim 人物资产（biped_demo 骨架 ×21 缩放身份）+ 空室 RT + 解析
人体信道模型叠加。

**关键发现**：sionna-rt PathSolver `los=True` 不建模 LOS 遮挡（金属板放链路正上
CSI 0.0 差异——ITU 薄墙模型直射径无条件计入）。因此人体信道效应采用解析模型
后处理叠加替代 RT 逐帧人体求解。

### HAR.1 语料设计

| 项 | 值 |
|---|---|
| RF | 2.452GHz / 128 子载波 × 312.5kHz = 40MHz（ESP32 HT40 实测口径，bin64=DC@2452） |
| 序列 | 3s × 100Hz = 300 帧 c64 |
| TX/RX | 均静态（路由器口径）：TX 角落 2.12m，RX 双墙位 1.2m（胸口高度——LOS 穿越人体躯干） |
| 活动（10 类）| walk / walk_slow / jog / stand_idle / wave / type_keyboard / sit_down / stand_up / fall / bend_pickup |
| 人数 | 1–4 人（HAR 单人 + PC 多人） |
| 身份 | 21 缩放 biped 身份（RL 体型比例：身高 0.85–1.15×） |
| 房间 | 复用量产 2500 库 scene.xml（采样 400 间） |
| 人体材质 | ITU wood + 自定义 εr=45/σ=1.5（人体等效参数） |
| 站位分层 | strong（LOS ±0.10m）6:3:1 mid/weak |

### HAR.2 语料统计

| 指标 | 值 |
|---|---|
| 总序列 | 1800 |
| 活动覆盖 | 10 类（每类 84 序列） |
| 人数 | 1 人 1260 / 2 人 180 / 3 人 180 / 4 人 180 |
| 身份 | 21 个，覆盖 2880 个身份标签 |
| 磁盘 | 1.32 GB |
| QC | 0 NaN / 0 缺失 / 0 损坏 |

### HAR.3 管线架构

```
har_bake.py    Isaac 人物 × 片段 -> 100Hz 逐帧 PLY + 关节轨迹（usd-core 手工蒙皮）
har_rt.py      空室 RT（无人体）-> 基线 CSI（1 次求解/序列）
har_channel.py 人体信道解析模型 -> 逐帧扰动叠加
har_build.py   编排器（采样矩阵 -> 烘焙 -> 空室 RT -> 模型叠加 -> 语料 + QC）
```

信道路径 = 空室 RT 基线 + 人体解析模型（LOS 阻挡衰减 + 双弹射散射）。
无逐帧 RT 求解——人体效应用解析模型替代（RT 对人体 PLY 产生 0 响应，
包括 LOS 阻挡/镜面/漫反射，金属板同样无效——ITU 薄墙模型约束）。

### HAR.4 关键坑（gate 1a–3 排查记录）

1. jointOrder 蒙皮配对：mesh jointOrder（跳过骨架根）≠ 骨架序，
   官方 ComputeJointInfluences 重映射在本构建静默失效——需自行映射
2. VtQuatf numpy 视图 (x,y,z,w)——实部在最后
3. 片段单位混用：walk 系米 / SitAndStand/Fall 系厘米——需单位自检归一
4. biped 内容 Y-up（stage 元数据 Z 不反映内容），RL 角色 Z-up
5. 官方 AnimQuery 在 HML/组合阶段跨进程不稳定（有时恒零/有时正常）
6. sionna-rt PathSolver los=True 不建模 LOS 遮挡（ITU 薄墙模型约束）
7. 室内 mesh 相对路径需替换为绝对路径（load_scene 按调用目录解析）

### HAR.5 采样矩阵

- HAR 单人：10 类 × 21 身份 × 2 房间 × 2 站位 ≈ 840
- PC 多人：人数 {2,3,4} × 180 序列 ≈ 540
- PI 补充：21 身份 × 20 上下文 ≈ 420
- 合计 ≈ 1800

### HAR.6 运行命令

```bash
# 空室 RT + 解析人体信道模型
CUDA_VISIBLE_DEVICES=0 python -m sionna_gen.har_build \
    --config configs/sionna_gen/har_esp32.yaml \
    --start 0 --num-sequences 900 --verbose-sequences
CUDA_VISIBLE_DEVICES=1 python -m sionna_gen.har_build \
    --config configs/sionna_gen/har_esp32.yaml \
    --start 900 --num-sequences 900 --verbose-sequences
# 多进程并行（8 进程）
# 每进程分配不同 --start/--num-sequences 区间
```

### HAR.7 待做（v2）

- RL 精确重定向（biped-bridge 两步法架构已实现于 har_retarget.py，时间box 1–2 天）
- LOD 三档减面（可选提速）
- jump 动作（需外部 mocap + retarget）
- 训练侧 pc_data HAR reader（训练机任务）

## ⚡ Phase HAR v2：感知语料 24h 版（2026-12-05 交付）

### HAR2.0 概要

`Phase HAR`（v1）的全面升级版（`sionna_har_dataset_v2/`），目标：**HAR/PC/PI 三任务
支持力 ×11**，同时修复 v1 的多处几何/信道缺陷。五连探针（probe1–5，2026-12-05）
定案信道方法论后全量生成。

### HAR2.1 探针结论（信道方法论的证据链）

| 探针 | 结论 |
|---|---|
| probe1 | **LOS 差分提取**：空室 solve 的 `los=True − los=False` 差分 = 直射径 CSI，\|h_los\| 与自由空间预测比值 **1.00**——解析阻挡衰减可作用在真实直射径幅度上 |
| probe1 | samples 500k vs 1M：人体扰动相对误差 mean 28%——500k 不可用 |
| probe2 | ITU 材质默认 `scattering_coefficient=0`：`diffuse_reflection=True` 是**空操作**（spec 与 diffuse 扰动逐位相同）；漫散射需显式设散射系数 |
| probe2 | binary PLY：场景加载 55ms→8ms（ASCII 解析慢 ~10×） |
| probe3 | 散射系数 0.4 下静态漫散射占 \|CSI\| 的 26–121%——显著分量，纳入空室基线（每实例一次，静态确定） |
| probe3/4 | **全场景逐帧人体 RT 不收敛**：人体 specular 扰动在 2M/4M/8M 采样下两两差 >200%——路径计数随采样线性增长（凸面连续镜面区域），场和无稳定值。**这是放弃"strong 层逐帧真 RT"的依据**，非成本妥协 |
| probe5 | 无房间局部场景人体扰动恒为零（无墙面把射线送回 RX）——"局部 RT 覆盖层"方案不成立 |

**定案**：三层级统一增强解析模型 `CSI = 空室基线（含静态漫散射） + Σ人[表面 40 点
Fresnel 散射 Γ(θ,f) + LOS 阻挡衰减（作用于真实直射径）]`。`strong_rt` 配置项保留
供实验，默认关闭。

### HAR2.2 v1 → v2 缺陷修复（v1 数据仍可用，但几何标签不保证）

1. **人体几何从未生效**：v1 bake 的 `joint_trajectory.npy` 存未缩放/未摆位的骨架
   局部坐标——信道模型看到的人体在世界原点附近，站位分层（strong=贴 LOS）从未
   真正生效；v2 全部世界系化（body_points/joints 均已摆位缩放）
2. **RT 注入二次摆位**：v1 bake 已摆位、XML 注入再摆一次；v2 注入恒等变换
3. **多人序列无人人体效应**：v1 `har_build.py` 多人 CSI = 纯基线（PC 任务无信号）；
   v2 逐人扰动求和
4. **weak 层从未被采到**：v1 `rng.choice(['strong','mid','mid'], p=[0.6,0.3,0.1])`；
   v2 tier_probs=[0.32,0.43,0.25]
5. **散射定标**：Γ/(d1·d2) 律隐含 0.12 m²/点 ×40 点 ≈ 4.9 m² 有效面积（比人体轮廓
   大一个量级）——v2 定标 `CAL·Γ·A_p·ang·sqrt(f/fc)/(λ·d1·d2)`，A_p=0.55 m²/K，
   SCATTER_CAL=0.02（凸面粗糙体非镜向双站效率，锚定文献口径人体 CSI 变化 1–10%）；
   pilot 实测典型扰动 0.5–8%，贴链路深阻挡 40–100%
6. **层级对路径类失效**（v2 pilot 自检发现）：折线起点曾是全房间随机点；改为首点
   强制 = 层级走廊站位
7. **墙位候选与 AP 重合**（probe1 发现 d=0.0m）：候选剔除距 TX<2m

### HAR2.3 语料设计

| 项 | 值 |
|---|---|
| RF | 同 v1：2.452GHz / 128×312.5kHz / 3s 窗 ×100Hz（bin64=DC） |
| RX 链路 | 全部墙位候选（6–8 个，剔除距 TX<2m），高度 U(0.8,1.6)m 各自独立 |
| TX | AP 水平位置不变，高度 U(0.8,1.6)m（v1 固定 2.12m） |
| 房间实例 | 400 房间 × 2 布局 = 800（TX/RX 高度 + 材质 εr/σ ±20% 抖动按实例） |
| 空室基线 | 每实例 3 solve（漫散射主解 / specular / LOS 差分），全生产复用 |
| 漫散射 | scattering_coefficient=0.4，静态并入基线 |
| 身份 | 42 = 21 RL 体型 × 2 人体测量学抽样（轴内 ±8%） |
| 动作 | walk/jog/walk_slow 沿折线跟随（首点=层级走廊位，步速保持片段原速）；sit 吸附可坐家具（无椅→地面坐变体；±3.0s 对称过渡窗）；bend 70% 吸附家具；fall 事件对齐切窗；wave/stand_idle/type 原生不足时 pingpong 填充 |
| 增广 | 速度 {0.8,1.0,1.25}×（时间拉伸）；LOS 线镜像 ×2（站位/路径反射，网格不翻转） |
| 窗口 | 6s 生产 → 7 窗（3s 窗 stride 0.5s）；fall 事件对齐 3s → 1 窗（保标签纯度） |
| 索引 | 窗口不落盘：`windows/*.jsonl`（按 (prod, t0_frame) 切片）；**train/test 划分按生产单元**，防重叠窗泄漏 |

### HAR2.4 采样矩阵与规模（vs v1）

| 组 | 生产 | 窗口 | v1 对照 |
|---|---|---|---|
| A 循环类 ×6（walk/jog/walk_slow/stand_idle/wave/type） | 每类 252 | 每类 1764 | 84–238 |
| B 坐起周期（sit_down/stand_up 共享，窗标签按相位拆分：1008/2520） | 504 | 3528 | 各 84 |
| C bend_pickup | 252 | 1764 | 84 |
| D fall | 504 | 504 | 84 |
| E PC 多人 {2,3,4} | 240 | ~1680 | 540（无人效应） |
| F PI 补充 | 84 | ~588 | 420 |
| **合计** | **3096** | **~18,648** | 1800（×10.4） |

层级 strong/mid/weak = 967/1322/807；PI 每身份窗数 ~470（v1 ~137 人次）。

### HAR2.5 生成成本（实测/pilot）

| 项 | 实测 |
|---|---|
| 单生产 | bake 30–104s（binary PLY 后比 v1 快 ~2×）+ 解析模型 1–2s |
| 空室基线 | ~6s/实例 × 800 ≈ 1.3h GPU（串行） |
| 全量 | 12 LPT worker 并行，预计 ~4–5h wall（v1：4–5h 但只有 1800 序列且拖尾 1.86×） |
| 存储 | ~15–20 GB（csi c64 + joints/body_points f32；v1 1.9GB） |

调度：成本估计 LPT（负载差 <1%）+ 生产级断点续跑（spec_fp 指纹）。

### HAR2.6 运行命令

```bash
PY=/home/wr/.conda/envs/sionna/bin/python
CFG=sionna_gen/har_esp32_v2.yaml
$PY -m sionna_gen.har_build --config $CFG --plan          # 采样矩阵+LPT -> plan.json
$PY -m sionna_gen.har_build --config $CFG --phase baselines
for k in {0..11}; do
  nohup $PY -m sionna_gen.har_build --config $CFG --phase produce --worker $k \
      > sionna_har_dataset_v2/worker_$k.log 2>&1 &
done
```

### HAR2.7 已知限制与待做

- 身份 = 缩放克隆（体型比例+步态尺度）——PI 的 sim-to-real 是三任务最大风险；
  DH 第二网格接入仍为中期项
- ESP32 前端损伤（噪声/CFO/AGC/子载波抽取）按用户决定暂不建模——sim2real
  最大不确定性
- 地面坐 clip 固有轻微入地（−0.09m，QC 记录项 ×458，全库唯一 QC 类型）
- sit_down 1008 窗低于其他循环类（1764）——过渡窗相位拆分固有；fall 504 为标签纯度设计
- SCATTER_CAL=0.02 为经验折减，如需可与实测 CSI 幅度分布做标定
- RL 精确重定向 / LOD / jump 同 v1 待做


## ⚡ G1：baselines_fm 基线扩产（代理模型监督，2026-12-19 交付）

### 背景

为"环境→空室基线代理模型"（训练机 fm_baseline）提供足量、**无材质抖动**
的 RT 空室基线监督。规格见 `G1_SPEC_baselines_fm.md`。

### 交付

`sionna_har_dataset_v2/baselines_fm/`（新目录，不覆盖 baselines/）：
- **10,800 实例 = (a) v2 400 房×2 布局孪生 800 + (b) 新房间池 1000 间×10
  布局 10,000**（2500 库采样、排除 v2 已用 400 间——代理训练房间与下游
  零相交）；×7 RX = **75,600 逐接收样本**（对标 ChannelFM-GT 39,900 的
  1.9 倍；房间多样性 1000+ vs 300 = 3.3 倍）
- npz 格式同现有 baselines/（csi/csi_spec/los_csi (7,128) c64 + tx/rx）+
  `_paths.npz` 路径导出；`manifest.json`（settings + 逐实例 room/layout/
  file/tx/rx/mat_jitter/twin）
- 求解设置与 chver=4 基线逐项一致，唯一例外 **mat_jitter=0**（ITU 标称值）
- 生成：16 分片（2 卡×8）**68 min**（RAM/加载并行化良好；先例 800 实例
  50 min）

### D85 发现（重要）：材质抖动自 v1 起从未真正生效

`apply_mat_jitter` 的材质读取 `float(相对介电常数)` 对 sionna 的 drjit
属性抛 TypeError，被 `except: pass` 静默吞掉——**v1/v2 全部基线本就是
ITU 标称材质**。fm 孪生 csi_spec 与现有基线逐位一致（相对差 0.000）实证。
已修复 getter（±20% 抖动实测生效），fm 口径 (1,1) no-op 守卫验证通过。
影响：① fm 孪生组与现有 baselines/ 逐位相同（保留——目录自包含）；②
config `mat_jitter: 0.2` 的历史语义失真已消除，未来使用真实生效；③ 生产
CSI 与 baselines/ 无需任何重做。

### 验收（G1 §5 全过）

实例 10,800（≥10,800 ✓）；新池 1000 间与 v2 400 间**零相交** ✓（孪生组
按定义=v2 400 间）；无重复 (room,layout) ✓；mat_jitter 全 0 ✓；npz 键/
形状 ✓（RX 恒 7）；无 NaN/Inf ✓；manifest.json ✓。

### 复现

```bash
CUDA_VISIBLE_DEVICES=<N> python -m sionna_gen.har_build \
    --config sionna_gen/har_esp32_v2.yaml --phase baselines-fm \
    --baselines-shard K/16     # 断点续跑；完成后 --phase baselines-fm-manifest
```


## ⚡ Phase HAR v3：四开关 RF 升级（chver=5，2026-12-21 交付）

### 背景（D88 收束后的既定路线）

D88 证明 2p 在 v2 构造下**构造性缺失**（表示层"求和阴影饱和"），并确认：
① 人体保真度升级（漫散射）优先级最高；②③④（5GHz/ULA/80MHz）按原计划
并行——改善精细动态类与角度/时延分辨。v3 = 四项独立开关一次升级、chver=5，
**采样矩阵与 v2 逐位一致**（同 seed_base → 同 3756 生产 → 单参数消融可归因；
v2/chver4 保留作对照臂）。规格：`har_esp32_v3.yaml`；数据集说明：
`sionna_har_dataset_v3/README.md`。

| 开关 | v2 (chver4) | v3 (chver5) |
|---|---|---|
| ① body_fidelity | off | patch_diffuse（确定性逐面片相位漫散射，subordinate cal 8.0e-4） |
| ② fc | 2.452 GHz | 5.5 GHz（802.11ac UNII） |
| ③ RX 天线 | 单天线 | 每 RX 4 元 ULA（λ/2，synthetic_array） |
| ④ 带宽 | 40 MHz / 128 SC | 80 MHz / 256 SC（SCS 312.5 kHz 不变） |

CSI 形状 (T, 7, 4, 256) c64；基线三件套同构 (7,4,256)；`spec_fp` 含
chver=5（与 v2 产物不互认）。TX 保持单天线；LOS 阻挡/多径遮挡机制不变。

### 阶段 0b：漫散射时间相干探针（预注册）

判据：确定性逐面片相位漫散射须 (a) 时间相干（同面片相位随帧连续——区别于
D81 已证伪的逐帧独立 MC diffuse 噪声）、(b) 随体速度单调去相关、(c) 优于
同幅度独立噪声对照。探针 `probe_diffuse_coherence.py` 三项全过 →
`body_fidelity='patch_diffuse'` 落地（`har_channel.py::patch_diffuse_csi`，
seed 20261220；每面片相位 = seed+面片号 确定性派生）。

### 阶段 0c：ITU P.2040 @5.5 GHz 打印（sionna rt 自带实现）

concrete εr 5.24 / σ 0.175；brick 3.91 / 0.031；marble 7.07 / 0.027；
floorboard 3.66 / 0.044（表内最低段 50–100 GHz，取最近段——sionna 求解器
行为）；metal PEC。εr 全部不随 f 变（b=0），σ 上调 → 材质域随机化逻辑
无需改动。数据集 README §4 存档。

### 阶段 2：baselines_fm v3（代理基线扩产，同 G1 规格）

G1 规格的 v3 口径重跑：**10,800 实例**（v2 400 间孪生 800 + 新房间池 1000
间×10 布局，与下游 400 间零相交），形状全部 (7,4,256)，mat_jitter=0，
`manifest.json` settings 块含四开关状态（fc_hz 5.5e9 / n_subcarriers 256 /
ula 4 / channel_version 5）。验收 G1 §5 全过。实测 6 分片 ×1800，
**0.67 h/分片（异常 0，wall ~40 min）**——D89d 转换提速后反超 v2 的 68 min。

### 阶段 3：生产重生成（3756，chver=5，2026-12-21 交付）

fast-path 复用 v2 烘焙（body_points/joints 逐位一致 → 单参数消融成立），
plan 用到的 793 个 (room,layout) 基线懒解覆盖零缺失。实测 **12 worker ×
313 生产，1.25–1.28 h/worker（异常 0，wall ~1.4 h）**；GPU0 被他进程占用
~14 GB 时降为 3+9 分卡规避 OOM。QC（全量 CSI 扫描）：3756 全交付、全部
(·,7,4,256) c64、无 NaN/Inf、窗 23,268（索引去重后与 meta 一致）、
PASS 3298 / 记录项 458（唯一类型"人体入地"，与 v2 同源同数）。
**`plan.json` 与 v2 MD5 逐位一致（f1f3ab55d00d）——采样矩阵与 worker
分配完全相同，消融对齐的根基。** 磁盘 ~110 GB。
首晚失败运行残留的 bake_p* 目录（~2 TB PLY 帧；fast 路径本无烘焙）已全量
清理——v3 生产目录口径 = v2 同构 4 文件（csi/meta/joints/body_points）。

### D89 事故链（复现须知——四条教训）

1. **D89b/c RF 漏参**：baseline_solve/baseline_paths_solve/phase_baselines_fm
   未透传 fc_hz/n_sub/ula，静默按 chver4 口径求解——fm 10,800 (7,128) 文件
   与生产懒解基线全部作废重解。教训：**新增 config 开关必须逐调用点核对透传**
   （冒烟验证形状 ≠ 既有文件口径正确——旧文件会被无指纹缓存复用）。
2. **基线缓存无指纹**：load_or_solve_baseline/load_baseline_paths 只查文件
   存在性，不校验口径——46 个修复前 (7,1,128) 基线混存。教训：口径变更
   后按形状全量扫描缓存；长期修 = 缓存 npz 记录 spec 指纹。
3. **YAML 科学计数法陷阱**：PyYAML 将 `8e-4`/`5.5e9`（不带小数点）解析为
   **字符串**——cal_d='8e-4' 深入到 patch_diffuse 内才崩（float×str
   TypeError）。修复 = yaml 写 `8.0e-4` + load_har_config 按 dataclass
   字段标注强制类型转换。教训：**任何新 YAML 数值字段必须带小数点**；
   `[fail]` 截断已放宽 120→300 字符（本次事故中被掩盖真因一轮）。
4. **cir→csi 性能**：天线×子载波扩容后朴素转换 2 min/实例 → 幅度剪枝 +
   逐 (rx,ant) complex64 转换后 3 s（D89d）。

### 观测层与下游适配

`har_receiver.py::apply_receiver_layer` 已扩维：(T, n_rx[, n_ant], K) 双口径
——每 (RX, 天线) 独立接收链（W(f)/相位/增益逐链抽取），3-D 输入与 v2 逐位
一致（回归测试通过）。**下游 corpus（XRF55_HAR/csi_jepa/sionna_har_v2_data.py）
仍为 v2 三维口径**——训练机锚点矩阵运行前需扩维适配（天线策略待定：ant0
最贴 v2 / 全 28 链 rx-major）+ 256 SC 的 tokenizer 配置；chver 读取逻辑
已存在（96–104 行），channel_std 缓存名会自动区分。

### 复现

```bash
PY=/home/wr/.conda/envs/sionna/bin/python
CFG=sionna_gen/har_esp32_v3.yaml
DS=sionna_har_dataset_v3
$PY -m sionna_gen.har_build --config $CFG --plan
# 阶段 2 fm（6 分片）：
$PY -m sionna_gen.har_build --config $CFG --phase baselines-fm --baselines-shard K/6
$PY -m sionna_gen.har_build --config $CFG --phase baselines-fm-manifest
# 阶段 3 生产（12 LPT worker；GPU0 被占时 3+9 分卡）：
for k in {0..11}; do
  g=1; [ $k -lt 3 ] && g=0    # 或按 nvidia-smi 现场调整
  CUDA_VISIBLE_DEVICES=$g nohup $PY -m sionna_gen.har_build --config $CFG \
      --phase produce --worker $k > $DS/worker_s3_$k.log 2>&1 &
done
```


## ⚡ Phase LOC v3：空室 UE 定位语料（5.5 GHz / 80 MHz / 4 元 ULA，2026-12-24 交付）

### 目标与来源

`sionna_loc_dataset_v3`：**1000 场景（scene_0 … scene_999）× 480 快照**空室 UE
定位语料。场景/轨迹/点云直接复用 `sionna_dataset`（rooms10 配方同一 2500 库，
scene id 一一配对；`env_pc.npz` 逐位复制）。方案 A 拓扑：1 固定 TX（`aps[0]`，
高 2.12 m，单天线）+ 1 沿既有 480 快照轨迹移动的 UE，UE 端装 **4 元 λ/2 ULA**
（`rx_rows=1, rx_cols=4, spacing_wl=0.5, pattern=iso, polarization=V,
synthetic_array=True`）。**不放人体**（`human_occluder=false`、`--human-frac 0`、
`human_blockage: null`；v3 `body_fidelity=patch_diffuse` 无人体不适用）。

### RF 口径（v3 物理升级，与 HAR v3 同设置）

fc **5.5 GHz**；**256 SC × 312.5 kHz = 80 MHz**（`subcarrier_offsets_hz =
(k−127.5)×312500 Hz`，无 DC bin，跨度 79.6875 MHz）；`max_depth=3`、
`samples_per_src=1e6`、**`scattering_coefficient=0.4` + `diffuse_reflection=True`**
（v3 HAR 主解同款）、ITU P.2040 材质（scene.xml 原值，无材质抖动）、
`refraction=True`、`diffraction=False`、`synthetic_array=True`、
`channel_version=5`。只写 `bw80` 一个带宽口径（不双写 narrow/wide）。

### 代码改动

- **`config.py`**：`BANDWIDTH_PRESETS` 新增 `'bw80': 312.5e3`；`GenConfig` 新字段
  `bandwidth_preset='narrow'` / `also_write_other_preset=True`（旧行为默认）/
  `scatter_coeff=0.0`（0=不改材质）/ `channel_version=5` / `scene_source_root=''`
  （复用既有场景库根：含 `scenes/` 与 `dataset/scene_<id>/env_pc.npz`）；
  `load_config` 加 YAML 科学计数法 str 类型护栏（HarGenConfig 同款）。
- **`build_cache.py`**：`--bandwidth` 可选值扩展为 preset 全集（含 bw80）；
  `scene_source_root` 模式从源库读 `scenes/scene_<id>`、复制 `env_pc.npz`
  （`--stages rt` 单独跑也保证复制）；`env_pc` 阶段在源存在时复制而非重采样；
  `--stages` 缺省/旧 dloc 路径保持不变。
- **`rt_runner.py::trace_scene_rooms10` 多天线输出**：
  1. `_solve`：cir 按 `har_rt._cir_to_csi` 的 size+tau 一致性规则归一为
     `(n_rx, n_ant, P)` 系数 + tau（synthetic_array 实测 tau 阵列级 `(n_rx,1,P)`
     → 广播到 `(n_rx,n_ant,P)`）；
  2. `_truncate`：逐快照按**跨天线总能量**排序保留 `N_PATH_SLOTS=26` 径，保留
     天线维与 tau 对齐、不足补零；
  3. `synth_csi`：全向量化 `einsum`（无逐链路 Python 循环）→ `ideal_csi
     (480,4,256) c64`、`estimated_csi (4,480,4,256) c64`（4 档 SNR 0/10/20/30 dB，
     原 noiseless/AWGN 公式与 nmse_db 不变）；n_ant=1 时 squeeze 回旧形
     `(480,256)/(4,480,256)` 保持兼容；
  4. `sidecar_pc.npz`：`p1_stats` 泛化为 `(n_ant,8)`（v3 → (4,8)；SISO 仍 (1,8)），
     `p2_stats (3,)` 不变；`bandwidth_preset` 修正为实际 preset（旧代码硬编码
     'narrow'）；
  5. `link_summary.csv` 列名列序与旧定位库完全一致；`sum_path_gain_db` 定义 =
     `10 log10(mean_a Σ_p |coef_a,p|²)`（天线平均，`run.json` 注明）；人体相关列
     0 占位（`human_yaw_rad` 沿用旧库无人体行 = 轨迹 heading yaw）；
  6. `csi.npz::metadata_json` 与 `run.json` 记录 `frequency_hz=5.5e9`、
     `bandwidth={preset:'bw80',n_subcarriers:256,delta_f_hz:312500.0}`、
     `rx_array={num_rows:1,num_cols:4,spacing_wl:0.5,synthetic_array:true}`、
     `channel_version:5`、`human_blockage:null`（+ `diffuse_reflection` /
     `scattering_coefficient`）。
- **`loc_v3_bw80.yaml`**：v3 定位预设（`out_root=sionna_loc_dataset_v3`、
  `scene_source_root=sionna_dataset`、`rt_rx_chunk=30`——480=16×30 均等块，
  峰值显存 ~5.7 GB 兼容被占用的卡；diffuse 开启后分块须固定以保持采样口径一致）。

### 冒烟验收（scene_0，全过）

`ideal_csi (480,4,256) c64` / `estimated_csi (4,480,4,256) c64`，无 NaN/Inf；
4 天线复相关非对角 0.05–0.40、逐快照相邻阵元相位差 std ~1.3 rad（非退化互异）；
`subcarrier_hz` 跨度 79.6875 MHz、中心 5.5e9、offsets 逐元素匹配；`link_summary.csv`
480 行、`ue_x/y/z` 与轨迹最大差 5e-7（6 位小数舍入）；`env_pc.npz` 与源逐位一致
（`xyz_fps (2048,3)`）；`run.json`/`metadata_json` 口径齐全；无 `csi_wide/narrow`
残留；SISO+narrow 兼容配置回测形状 `(480,256)/(4,480,256)`、p1 `(1,8)` 正常。

### 量产与 QC

- **规模**：1000 场景 × 480 快照 = 480,000 快照；磁盘 **~18 GB**（~18 MB/场景）；
  `rt_timing.csv` 1000 行无重复。单场景 `solve_s` mean 13.25 s（p50 13.08 /
  p90 16.72 / max 25.56）、`cfr_s` mean 1.21 s（p90 1.29 / max 2.13）——矢量合成
  达"个位数到十几秒"目标。
- **量产 wall**：12:12:23 → 14:22:18 ≈ 2 h10 m。GPU0 分片 0–499 完成（6828 s）；
  GPU1 分片 500–952 后因**共享卡上他人进程占 17 GB 显存**触发 drjit CUDA OOM
  （进程级不可捕获），缺失 953–999 由 GPU0 断点续跑 423 s 补齐。教训：共享 GPU
  批量任务用 `rt_rx_chunk=30`（峰值显存 ~5.7 GB）+ 周期检查点/断点续跑。
- **全量 QC**（`qc_loc_v3.py` 逐场景读 18 GB）：999 场景全项通过 + 1 个继承零径
  场景 scene_29（源 rooms10 封闭 TX 几何，旧库同 id 亦 `snapshots_with_paths=0`
  全零 CSI；非 v3 问题，训练按 `valid_snapshot.any()` / `snapshots_with_paths>0`
  过滤）。旧库 0–999 其余 7 个旧零径场景在 v3 diffuse 下已获得路径
  （124:8/480，195:278/480，225/382/901/979:480/480）。全量检查项：形状/类型/
  有限性、频率轴与 offsets、`metadata_json`/`run.json` 口径、CSV 480 行且 UE
  轨迹一致（≤1e-5）、`env_pc` 与源逐位一致、sidecar 形状、无 narrow/wide 残留、
  非零场景 4 天线响应非退化互异。
- **数据交付**：`sionna_loc_dataset_v3`（README 随数据分发）；同步目标
  `/mnt/DataDrive164/wr/sionna_loc_dataset_v3`（本生成机 `/mnt/DataDrive164`
  未挂载，需在挂载该盘的机器执行复制）。
