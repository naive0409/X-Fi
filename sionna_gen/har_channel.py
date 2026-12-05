"""har_channel：人体信道解析模型 v2（叠加到空室基线 CSI 上）。

物理背景：sionna-rt 的 PathSolver（镜面反射 + los=True 直射径）在 ITU
薄墙模型下对人体遮挡体不产生任何 CSI 响应（实测：金属板/木块/人体网格
放在收发链路上均产生 0.0 相对差——2026-12-04 系统排除）。

v2 变更（探针 1/2 依据，2026-12-05）：
  1) LOS 阻挡衰减作用在真实直射径上：los_csi 由空室 solve 的
     los=True − los=False 差分提取（探针1：|h_los| 与自由空间预测比值
     1.00），阻挡时按穿透深度衰减该径。v1 是对归一化幅度 1 直减，强多径
     房间里遮挡深度系统性偏差。
  2) 散射点 = 人体网格表面固定顶点子集（40 点，bake 输出 body_points.npy，
     世界系）；v1 是 8 个骨架关节。
  3) 散射幅度物理光学定标：amp = Γ·A_p·ang·sqrt(f/fc)/(λ·d1·d2)，
     A_p = 人体轮廓面积（~0.55 m²）/点数。初版 Γ/(d1·d2) 律隐含 A_p=λ/点
     （合计 4.9 m²，比人体大一个量级）——pilot 核验发现扰动达基线 5–120 倍
     后修正。ang = 0.5+0.5·cosΔ（镜面折返方向一致性，后向增强）。
  4) 几何全部用世界系人体点——v1 传的是未缩放/未摆位的骨架局部坐标，
     站位分层（strong=贴 LOS）在信道模型里从未真正生效。

混合分工（探针 2/3）：
  strong 层 = 逐帧人体 specular RT（本模型只补 LOS 阻挡项）
  mid/weak  = 本模型全量（表面散射 + LOS 阻挡）
  墙面漫散射在空室基线一次性解出（静态确定）；逐帧 diffuse 是独立 MC
  实现，会给时序 CSI 加与运动无关的噪声，故不逐帧开启。

模型输入：每帧人体表面点世界坐标 (T,K,3)（Z-up m）。
模型输出：复数扰动 (T,F)，按 RX 独立计算后叠加（v1 把 rx0 扰动复用到
全部 RX，v2 修正为逐 RX 计算）。
"""
import numpy as np

C_LIGHT = 299_792_458.0
LOS_BLOCKAGE_DB = 20.0            # 人体遮挡直射径的衰减（文献典型 10-30dB）
BODY_REFLECT_COEFF = 0.35         # 人体表面反射系数（含吸收，幅度口径）
BODY_AREA_M2 = 0.55               # 人体有效轮廓面积（随身份体型缩放）
SCATTER_CAL = 0.02                # 非镜向双站散射效率（凸面粗糙体经验折减；
#                                 锚定文献口径：人体引起 CSI 幅度变化 1–10%）
BLOCK_RADIUS = 0.30               # 人体横截面近似半径（遮挡判定）


def los_blockage_series(tx, rx, body_points, block_db=LOS_BLOCKAGE_DB):
    """逐帧 LOS 阻挡判定 -> 线性衰减序列 (T,)，1.0 = 无阻挡。

    阻挡深度 = 人体表面点到 LOS 线的最近穿越深度（半径 BLOCK_RADIUS 内），
    衰减按穿透深度线性缩放（中心贴线 = 满衰减）。向量化 (T,K) 几何。"""
    tx = np.asarray(tx[:3], dtype=np.float64)
    rx = np.asarray(rx[:3], dtype=np.float64)
    P = np.asarray(body_points, dtype=np.float64)          # (T,K,3)
    u = rx - tx
    span = float(np.linalg.norm(u))
    u_norm = u / max(span, 1e-9)
    w = P - tx[None, None, :]
    proj = w @ u_norm                                       # (T,K)
    perp = w - proj[..., None] * u_norm[None, None, :]
    dist = np.linalg.norm(perp, axis=-1)
    within = (proj > 0.0) & (proj < span)
    pen = np.where(within & (dist < BLOCK_RADIUS), BLOCK_RADIUS - dist, 0.0)
    depth = pen.max(axis=1)                                 # (T,)
    atten_db = block_db * (depth / BLOCK_RADIUS)
    return 10 ** (-atten_db / 20.0)


def scatter_csi(tx, rx, body_points, freqs, gamma0=BODY_REFLECT_COEFF,
                a_body=BODY_AREA_M2, cal=SCATTER_CAL):
    """人体表面双弹射径（TX->表面点->RX）。返回 (T,F) complex128。

    定标：amp = CAL·Γ·A_p·ang·sqrt(f/fc) / (λ·d1·d2)，A_p = a_body/K。
    - v1 律 Γ/(d1·d2) 隐含 A_p = λ/点（合计 4.9 m²，比人体大一个量级）
    - PO 平板律（CAL=1）仍高 10–30×：凸面粗糙体非镜向双站散射效率远低
      于平板镜向——CAL=0.02 经验折减，锚定文献口径（人体 CSI 变化 1–10%）
    ang = 0.5+0.5·cosΔ（镜面折返方向一致性）；相位 = exp(-j2πf·(d1+d2)/c)"""
    tx = np.asarray(tx[:3], dtype=np.float64)
    rx = np.asarray(rx[:3], dtype=np.float64)
    P = np.asarray(body_points, dtype=np.float64)          # (T,K,3)
    freqs = np.asarray(freqs, dtype=np.float64)
    fc = float(freqs.mean())
    lam = C_LIGHT / fc
    K = P.shape[1]
    a_p = a_body / max(K, 1)
    d1 = np.linalg.norm(P - tx[None, None, :], axis=-1)    # (T,K)
    d2 = np.linalg.norm(P - rx[None, None, :], axis=-1)
    tau = (d1 + d2) / C_LIGHT
    v_in = (P - tx[None, None, :]) / np.maximum(d1[..., None], 1e-9)
    v_out = (rx[None, None, :] - P) / np.maximum(d2[..., None], 1e-9)
    cos_d = np.einsum('tki,tki->tk', -v_in, v_out)          # (T,K)
    ang = 0.5 + 0.5 * cos_d
    g = (cal * gamma0 * a_p * np.sqrt(freqs[None, None, :] / fc)
         * ang[..., None])                                  # (T,K,F)
    amp = g / np.maximum(lam * d1[..., None] * d2[..., None], 1e-9)
    ph = np.exp(-2j * np.pi * freqs[None, None, :] * tau[..., None])
    return (amp * ph).sum(axis=1)


def body_channel_model(tx, rx, body_points, freqs, los_csi=None,
                       block_db=LOS_BLOCKAGE_DB,
                       gamma0=BODY_REFLECT_COEFF, a_body=BODY_AREA_M2,
                       cal=SCATTER_CAL):
    """逐帧人体扰动 (T,F)，叠加到空室基线。按 RX 独立调用。

    body_points: (T,K,3) 世界系人体表面点（har_bake 输出 body_points.npy）
    los_csi: (F,) 该 RX 空室直射径 CSI（har_rt.baseline_solve 差分提取）。
             None 时退化为对单位幅度直射径衰减（仅供对齐实验）。
    a_body: 有效轮廓面积（按身份体型缩放，har_build 传入）。"""
    freqs = np.asarray(freqs, dtype=np.float64)
    atten = los_blockage_series(tx, rx, body_points, block_db)
    los_ref = (np.asarray(los_csi, dtype=np.complex128) if los_csi is not None
               else np.ones(len(freqs), dtype=np.complex128))
    pert = np.outer(atten - 1.0, los_ref)
    pert += scatter_csi(tx, rx, body_points, freqs, gamma0, a_body, cal)
    return pert
