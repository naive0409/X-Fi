"""GenConfig：管线全部参数（单点真相，yaml 覆盖）。

Phase PC（2026-11-27）：布局切换为 rooms10 对齐（layout='rooms10'，新主线）——
3.5GHz、单 TX-SISO、UE 轨迹 480 快照@60Hz、可选人体遮挡、cir/csi/run.json 输出
（与 3D_dataset/dataset_10rooms 逐键同构）。旧 DLoc 对齐（layout='dloc'，
2.412GHz、1-4 AP 2x2 UPA、静态 UE 点）deprecated：显式 yaml 覆盖 +
`legacy_dloc.yaml` 可复现旧默认，管线代码保留未删。
带宽双口径（--bandwidth 覆盖 delta_f_hz）：narrow = 256x30kHz = 7.68MHz
（10rooms 同款）；wide = 256x390.625kHz ≈ 100MHz（张量形状不变，仅频谱口径变）。
"""
import os
from dataclasses import dataclass, asdict, fields

import yaml

# deprecated（layout='dloc' 专用）
N_AP_SLOTS = 4          # 与 DLoc 缓存/模型对齐的 AP 槽位数
N_SUBCARRIERS = 234
BAND_W = 26             # 234 = 26 x 9（与 build_dloc_cache / tokenizer patch_t 一致）
N_BANDS = N_SUBCARRIERS // BAND_W
ROWS_PER_AP = 8         # (4 ant) x (re, im) 交错行——FPCSIJEPA tokenizer 约定

# rooms10 对齐常量（与 dataset_10rooms run.json/cir.npz 逐键同源）
N_PATH_SLOTS = 26                   # cir 径槽位（10rooms 同款）
CIR_MAX_PATHS = N_PATH_SLOTS
BANDWIDTH_PRESETS = {
    # 'narrow' = dataset_10rooms 同款（SCS 30kHz）；'wide' = 100MHz（形状不变）
    # 'bw80' = 80MHz（SCS 312.5kHz；v3 定位语料，256 子载波 → 5.5GHz 802.11ac 口径）
    'narrow': 30e3,
    'wide': 390.625e3,
    'bw80': 312.5e3,
}
# 人体 8 段轮廓 [z_m, 横向半径_m, 前后半径_m]（dataset_10rooms run.json 逐值同源）
HUMAN_PROFILE = (
    (0.00, 0.10, 0.07), (0.14, 0.12, 0.08), (0.85, 0.16, 0.10),
    (1.05, 0.19, 0.12), (1.37, 0.23, 0.12), (1.49, 0.10, 0.085),
    (1.63, 0.10, 0.095), (1.78, 0.04, 0.04),
)


@dataclass
class GenConfig:
    # ---- 布局（Phase PC 主线 = rooms10；'dloc' deprecated）
    layout: str = 'rooms10'          # 'rooms10' | 'dloc'
    # ---- RF / CSI（rooms10 对齐；fc/SCS 与 dataset_10rooms run.json 一致）
    fc_hz: float = 3.5e9             # 3.5 GHz（10rooms 同款）
    n_subcarriers: int = 256         # 10rooms 同款（含 DC）
    delta_f_hz: float = 30e3         # SCS 30kHz -> 7.68MHz（'wide' 预设由 --bandwidth 覆盖）
    normalize_delays: bool = False  # 保留绝对到达相位（TOF 信息）；消融可开
    # ---- 天线（PlanarArray；间距单位 = 波长倍数。rooms10 = 单 TX/单 RX 各 1 天线 SISO）
    tx_rows: int = 1                # rooms10：单天线 iso（10rooms 的 TX 无阵列）
    tx_cols: int = 1
    tx_spacing_wl: float = 0.5
    tx_pattern: str = 'iso'
    tx_polarization: str = 'V'
    rx_rows: int = 1                # UE 单天线全向
    rx_cols: int = 1
    rx_spacing_wl: float = 0.5
    rx_pattern: str = 'iso'
    rx_polarization: str = 'V'
    # ---- 设备布置（rooms10：单 TX 近墙角高 2.12m；UE 沿轨迹高 1.25m）
    ap_height_m: float = 2.12       # rooms10：TX 安装高（10rooms run.json tx z=2.12）
    ue_height_m: float = 1.25       # UE 高（10rooms 同款，背在身上的接收机）
    n_ap_min: int = 1               # rooms10：恒 1 个 TX（n_ap_weights 退役）
    n_ap_max: int = 1
    n_ap_weights: tuple = (1.0,)    # deprecated（layout='dloc' 用）
    n_ue: int = 50                  # deprecated（layout='dloc' 静态 UE 点数）
    # ---- 轨迹（Isaac 替代：解析轨迹；10rooms = 480 快照@60Hz、UE ≈0.77 m/s）
    n_snapshots: int = 480
    snapshot_rate_hz: float = 60.0
    traj_speed_m_s: float = 0.8     # 名义速率 m/s（实际由折线长度/时长归一）
    traj_clearance_m: float = 0.2   # 轨迹点距障碍/外墙的最小净空
    sensor_time_offset_s: float = 0.0  # sensor_time = capture_time + offset（10rooms 有 IMU 会话偏移，本库无需）
    # ---- 人体遮挡（用户决策：保留 + config 开关；轮廓逐值同 10rooms run.json）
    human_occluder: bool = True
    human_offset_m: float = 0.14    # 人体中心与 UE 的水平偏移（10rooms 恒 0.140m）
    human_height_m: float = 1.78
    human_material: str = 'wood'    # 人体近似材质（理想吸收体以后处理路径剪枝实现）
    human_profile: tuple = HUMAN_PROFILE
    human_sight_core_frac: float = 0.5  # 人体视线遮挡判据：躯干核心半径 = 该倍数 ×
                                        # min(横向,前后)半径（"躯干轴心穿越"才算遮挡，
                                        # 见 rt_runner._human_blocks_sight——UE 本体在
                                        # 人体轮廓内，端点触及不能作判据）
    snr_tiers_db: tuple = (0, 10, 20, 30)   # estimated_csi 的 4 档 SNR（10rooms 同款）
    bandwidth_preset: str = 'narrow'        # 主带宽口径（BANDWIDTH_PRESETS 键）；--bandwidth 可覆盖
    also_write_other_preset: bool = True    # 同 solve 双写另一口径（narrow<->wide）；v3 定位语料关
    scatter_coeff: float = 0.0              # 墙面/家具 scattering_coefficient（0 = 不改材质，旧行为）
    channel_version: int = 5                # 信道装配版本（写入 run.json / metadata_json）
    scene_source_root: str = ''             # 复用既有 rooms10 场景库根（含 scenes/ 与 dataset/env_pc）；
    #                                         空 = 用 out_root 自身（scenes 阶段生成 / env_pc 现导出）
    # ---- 环境点云（替代 Isaac lidar：mesh 表面采样；每场景一张静态图）
    pc_full_points: int = 40960     # 全分辨率表面采样点数
    pc_fps_points: int = 2048       # FPS 下采样（模型输入规模）
    env_pc_include_ceiling: bool = False  # 点云是否含房顶（用户决策 2026-11-28 默认不含，
                                          # 对齐真实 SLAM 采集；RT 场景天花板保留物理反射）
    # ---- 射追（PathSolver；主线不开绕射——开销 3-10 倍，留开关做对照）
    max_depth: int = 3
    samples_per_src: int = 1_000_000
    rt_rx_chunk: int = 64           # solveA 的 Receiver 分块（显存 ∝ 块大小×samples_per_src，
                                    # 480 全批量 @1e6 会 OOM；deterministic+seed 下分块
                                    # 不改变逐 RX 结果，仅控显存）
    los: bool = True
    specular_reflection: bool = True
    diffuse_reflection: bool = False
    refraction: bool = True         # 穿墙（thin-wall 模型）
    diffraction: bool = False
    synthetic_array: bool = True
    # ---- 场景配方（地板 concrete、外围墙 brick、0-3 隔墙 + 0-2 圆柱全 marble；
    #      扩展：1-2 面分房隔墙（贯通房间、带 1-2 门洞）+ 0-4 件家具 wood/metal。
    #      房间尺寸（用户决策 2026-11-28）：w,d 逐场景独立 U(7,15)m、h 固定 3m）
    room_w_m: float = 10.0         # 固定尺寸模式（room_size_range_m=None 时生效）
    room_d_m: float = 10.0
    room_h_m: float = 3.0
    room_size_range_m: tuple = (7.0, 15.0)  # 逐场景 [w,d] 均匀采样范围；None = 固定尺寸
    wall_thickness_m: float = 0.1   # RT 几何实际厚度（thin-box，材质 thickness 同值）
    n_divider_min: int = 0          # 分房隔墙（轴对齐、开门洞；用户决策 2026-11-28：
    n_divider_max: int = 2          # 真实环境贯通隔墙少见，0-2 面均匀、1/3 场景无隔墙）
    n_partition_max: int = 3        # 追加随机朝向大理石隔墙（0-3，MUSE-FM 配方）
    n_column_max: int = 2           # 柱子 0-2（圆柱 r 0.15-0.35m / 方柱边长 0.3-0.8m 各半，
                                    # 用户决策 2026-11-28 增加方柱；marble，贯通全高）
    n_furniture_max: int = 4        # 家具级低障碍（0-4，wood/metal）
    door_width_m: float = 0.9
    door_height_m: float = 2.1
    # ---- floorplan 渲染（FLOORPLAN_SPEC.md 标准，全局常量永不 resize）
    scale_px_per_m: int = 16
    canvas_px: tuple = (1024, 464)  # 64 x 29 m 全局画布
    margin_m: float = 1.0
    native_res_m: float = 0.1       # 几何光栅化原生分辨率（DLoc 掩码同款）
    cell_m: float = 0.2             # 张量格元（0.1m 的 2x 池化）
    patch_m: float = 4.0            # raster patch（20 格元）
    canvas_m: tuple = (64.0, 29.0)
    unknown_free_dist_m: float = 1.0
    # ---- 数据集与随机
    seed_base: int = 3407
    out_root: str = 'sionna_dataset'  # 生成产物根（scenes/floorplan/tensors/cache/preview）

    def meta_dict(self):
        return asdict(self)


def load_config(path=None):
    "默认配置 + yaml 逐键覆盖（未知键报错，防拼写静默错参）。"
    cfg = GenConfig()
    if path:
        with open(path) as f:
            over = yaml.safe_load(f) or {}
        known = {f.name for f in fields(GenConfig)}
        unk = set(over) - known
        if unk:
            raise KeyError(f'未知配置键: {sorted(unk)}')
        for k, v in over.items():
            setattr(cfg, k, v)
        # 类型护栏：PyYAML 把 8e-4 / 5.5e9 这类无小数点科学计数法解析为 str，
        # 按 dataclass 字段标注强制转回数值（HarGenConfig 同款护栏）。
        ann = {f.name: f.type for f in fields(GenConfig)}
        for k, v in vars(cfg).items():
            t = str(ann.get(k, ''))
            try:
                if 'float' in t and isinstance(v, str):
                    setattr(cfg, k, float(v))
                elif 'int' in t and isinstance(v, str):
                    setattr(cfg, k, int(float(v)))
            except (TypeError, ValueError):
                pass
    return cfg


@dataclass
class HarGenConfig:
    """HAR 感知语料生成参数 v2（24h 版采样矩阵，2026-12-05 与用户定稿；
    单点真相在 sionna_gen/har_build.py，yaml 逐键覆盖）。RF 常量在
    sionna_gen/har_rt.py。生产单元 = 身份×活动×房间布局实例×层级×速度×镜像；
    不对称烘焙（strong 3s=1 窗逐帧 RT，mid/weak 6s=7 窗解析），窗口切片
    stride 0.5s，划分按生产单元防泄漏。"""
    out_root: str = 'sionna_har_dataset_v2'
    scene_root: str = 'sionna_dataset/scenes'   # 复用量产 2500 房间（零改动）
    n_rooms: int = 400                          # 采样房间数
    n_layouts: int = 2                          # 每房间布局实例（TX/RX 高度+材质抖动）
    fps_out: float = 100.0
    window_s: float = 3.0
    window_stride_s: float = 0.5                # 窗口切片步长
    seed_base: int = 2026                       # 规划采样种子
    # 人体等效材质（har_rt.BODY_* 为执行常量，此处仅文档化口径）
    body_permittivity: float = 45.0
    body_conductivity: float = 1.5
    # 采样矩阵
    id_draws: int = 2                           # 21 RL 体型 × draws = 42 身份
    anthro_jitter: float = 0.08                 # 人体测量学抽样轴内抖动
    speed_factors: tuple = (0.8, 1.0, 1.25)     # 动作速度增强
    mirror: bool = True                         # LOS 线镜像增广
    tier_probs: tuple = (0.32, 0.43, 0.25)      # strong/mid/weak 层级占比
    bake_s_cycle: float = 6.0                   # 常规生产烘焙时长（→7 窗）
    fall_bake_s: float = 3.0                    # fall 事件对齐烘焙（→1 窗，保标签纯度）
    strong_rt: bool = False                     # strong 层逐帧全场景人体 RT
    # （探针4：2M/4M/8M 两两扰动差 >200% 不收敛——默认关闭，仅实验用）
    sit_rooms_per_id: int = 2                   # 坐起周期生产配额（每身份每速度每镜像）
    bend_rooms_per_id: int = 1
    fall_rooms_per_id: int = 2
    pc_counts: tuple = (2, 3, 4)                # PC 多人生产人数档
    pc_per_count: int = 80
    pi_prods_per_id: int = 1                    # PI 补充生产（×2 镜像）
    # RT
    rt_sps: int = 1_000_000                     # strong 逐帧 specular solve
    baseline_sps: int = 1_000_000               # 空室基线（每实例 3 次 solve）
    mat_jitter: float = 0.2                     # 材质 εr/σ ±20% 域随机化
    scatter_coeff: float = 0.4                  # 墙面/家具漫散射系数
    path_occlusion: bool = True                 # D83b：人体对房间多径的遮挡
    channel_version: int = 4                    # 信道装配版本（入 spec_fp——
    #                                           D83b：CAL RT 锚定 0.0026 + 多径
    #                                           遮挡；递增触发全量 CSI 重做）
    workers: int = 12                           # LPT 分配进程数（plan 时使用）
    # G1 baselines_fm：代理模型基线扩产（无材质抖动空室基线；与生产 CSI 独立）
    fm_n_rooms: int = 1000                      # 新房间池（2500 库排除 v2 已用 400 间）
    fm_layouts: int = 10                        # 新池每房间布局数
    fm_mat_jitter: float = 0.0                  # fm 基线材质抖动（一律 0——ITU 标称值）
    fm_out_dir: str = 'baselines_fm'            # 输出目录（out_root 下；不覆盖 baselines/）
    fm_twin_source: str = 'sionna_har_dataset_v2'  # 孪生/排除房间源（chver4 语料的 productions；v3 换根时必须指回）
    # v3 四开关（channel_version=5；全部独立、保留 chver=4 作对照）
    rf_fc_hz: float = 2.452e9                   # ② 5GHz 预设改 5.5e9（802.11ac UNII 频段）
    rf_n_sub: int = 128                         # ④ 80MHz 预设改 256（SCS 312.5kHz 不变）
    rf_ula: int = 1                             # ③ 每 RX ULA 元数（v3=4，λ/2 间距）
    body_fidelity: str = 'off'                  # ① off | patch_diffuse（0b 验证安全）
    body_diffuse_cal: float = 8e-4              # 漫散射 subordinate 定标（≈0.3× specular）


def load_har_config(path=None):
    "HAR 配置加载（同 load_config 语义，作用于 HarGenConfig）。"
    cfg = HarGenConfig()
    if path:
        with open(path) as f:
            over = yaml.safe_load(f) or {}
        known = {f.name for f in fields(HarGenConfig)}
        unk = set(over) - known
        if unk:
            raise KeyError(f'未知配置键: {sorted(unk)}')
        for k, v in over.items():
            setattr(cfg, k, v)
        # 类型护栏：YAML 将 8e-4 / 5.5e9 这类无小数点科学计数法解析为 str
        # （v3 曾因此 cal_d='8e-4' 在 patch_diffuse 内 float×str 崩溃），
        # 按 dataclass 字段标注把 str 数值强制转换回 float/int。
        ann = {f.name: f.type for f in fields(HarGenConfig)}
        for k, v in vars(cfg).items():
            t = str(ann.get(k, ''))
            try:
                if 'float' in t and isinstance(v, str):
                    setattr(cfg, k, float(v))
                elif 'int' in t and isinstance(v, str):
                    setattr(cfg, k, int(float(v)))
            except (TypeError, ValueError):
                pass
    return cfg


def scene_seed(cfg, scene_id):
    "每场景独立确定性种子（场景几何/设备布置/RT 同源）。"
    return int(cfg.seed_base) * 1_000_003 + int(scene_id)


def out_dirs(cfg):
    """产物目录布局。

    layout='rooms10'：scenes/<几何源文件> + dataset/scene_<id>/{env_pc.npz,
    radio/{cir,csi,link_summary,run.json}}（与 3D_dataset/dataset_10rooms/room<k>/
    {lidar->env_pc, radio/} 同构——消费层一套代码读两库）+ deprecated cache/。
    layout='dloc'：原布局不变（deprecated）。
    """
    root = cfg.out_root
    if cfg.layout == 'rooms10':
        return {
            'root': root,
            'scenes': os.path.join(root, 'scenes'),   # scene_<id>/{scene.xml, meshes/, metadata.json}
            'dataset': os.path.join(root, 'dataset'),  # scene_<id>/{env_pc.npz, radio/}（消费层入口）
            'floorplan_ds': os.path.join(root, 'floorplan', 'SIONNA'),  # QC 可选（FLOORPLAN_SPEC）
            'tensors': os.path.join(root, 'tensors'),  # deprecated（raster 管线）
            'cache': os.path.join(root, 'cache'),      # deprecated（dloc 同构）
            'preview': os.path.join(root, 'preview'),  # 仅可视化（radio map 等，不入数据集）
        }
    return {
        'root': root,
        'scenes': os.path.join(root, 'scenes'),
        'floorplan_ds': os.path.join(root, 'floorplan', 'SIONNA'),
        'tensors': os.path.join(root, 'tensors'),
        'cache': os.path.join(root, 'cache'),
        'preview': os.path.join(root, 'preview'),
    }
