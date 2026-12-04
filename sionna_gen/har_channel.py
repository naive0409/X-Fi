"""har_channel：人体信道解析模型（后处理叠加到空室 RT CSI 上）。

物理背景：sionna-rt 的 PathSolver（镜面反射 + los=True 直射径）在 ITU
薄墙模型下对人体遮挡体不产生任何 CSI 响应（实测：金属板/木块/人体网格
放在收发链路上均产生 0.0 相对差——2026-12-04 系统排除）。

本模块用解析模型在 CSI 上叠加人体效应：
  1) LOS 阻挡衰减：人体躯干遮挡直射径时，直射径分量衰减 20dB
  2) 人体双弹射散射：TX→人体→RX 的间接径（每次人体散射幅度系数 Γ）
  3) 时变扰动：人体关节微动导致的相位调制

模型输入：每帧人体关键点世界坐标（从 bake 骨架关节世界矩阵提取）。
模型输出：复数增益矩阵 (T, n_subcarriers)，叠加到空室基线 CSI 上。
"""
import numpy as np

C_LIGHT = 299_792_458.0
LOS_BLOCKAGE_DB = 20.0            # 人体遮挡直射径的衰减（文献典型 10-30dB）
BODY_REFLECT_COEFF = 0.15         # 人体表面反射系数（ wood 近似，简化）
N_SCATTER_POINTS = 8              # 人体散射点数


def _los_blockage_db(tx, rx, body_points):
    """几何 LOS 遮挡判定 + 穿透深度。

    body_points: (K, 3) 人体关键点世界坐标（Z-up m）
    返回: (blocked: bool, atten_linear: float)——阻挡衰减线性系数。
    """
    tx = np.asarray(tx[:3], dtype=np.float64)
    rx = np.asarray(rx[:3], dtype=np.float64)
    u = rx - tx
    u_norm = u / max(np.linalg.norm(u), 1e-9)
    # 每个人体关键点到 LOS 线的距离
    max_penetration = 0.0
    for p in body_points:
        w = p - tx
        proj = float(np.dot(w, u_norm))
        if proj < 0 or proj > np.linalg.norm(u):
            continue
        perp = w - proj * u_norm
        dist = float(np.linalg.norm(perp))
        if dist < 0.30:                           # 人体半径 ~0.3m
            # 穿透深度：中心穿过 LOS 越深，衰减越大
            max_penetration = max(max_penetration, 0.30 - dist)
    blocked = max_penetration > 0.0
    if blocked:
        atten_db = LOS_BLOCKAGE_DB * (max_penetration / 0.30)
        atten_linear = 10 ** (-atten_db / 20)
    else:
        atten_linear = 1.0
    return blocked, atten_linear


def _body_scatter_paths(tx, rx, body_points, freqs, body_reflect=BODY_REFLECT_COEFF):
    """人体表面散射双弹射径（TX→body point→RX）。

    返回: (paths_csi (n_freqs,) 复数, paths_delays (n_points,) 秒)
    """
    tx = np.asarray(tx[:3], dtype=np.float64)
    rx = np.asarray(rx[:3], dtype=np.float64)
    csi_scatter = np.zeros(len(freqs), dtype=np.complex128)
    for p in body_points[:N_SCATTER_POINTS]:
        d1 = float(np.linalg.norm(tx - p))
        d2 = float(np.linalg.norm(rx - p))
        d_total = d1 + d2
        tau = d_total / C_LIGHT
        # 自由空间传播损耗（双程）
        amplitude = body_reflect / (d1 * d2)
        # 频域响应：A · exp(-j2πf·τ)
        ph = np.exp(-2j * np.pi * freqs * tau)
        csi_scatter += amplitude * ph
    return csi_scatter


def body_channel_model(tx, rx, body_points_per_frame, freqs,
                       blockage_db=LOS_BLOCKAGE_DB):
    """逐帧人体信道模型。

    参数:
      tx: (3,) 发射机位置
      rx: (3,) 接收机位置
      body_points_per_frame: list[(K,3) ndarray] 每帧人体关键点
      freqs: (F,) 子载波频率

    返回: (T, F) 复数扰动矩阵（叠加到空室基线上）
    """
    T = len(body_points_per_frame)
    F = len(freqs)
    perturb = np.zeros((T, F), dtype=np.complex128)
    for t, bp in enumerate(body_points_per_frame):
        # 1) LOS 阻挡
        blocked, atten = _los_blockage_db(tx, rx, bp)
        if blocked:
            perturb[t] -= (1 - atten) * 1.0       # 直射径衰减（归一化到 1）
        # 2) 人体散射双弹射径
        scatter = _body_scatter_paths(tx, rx, bp, np.asarray(freqs))
        perturb[t] += scatter
    return perturb
