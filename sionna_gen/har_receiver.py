"""har_receiver：接收机等效观测层（读取口径变换，非信道物理）。

背景（D75–D80，2026-12-10）：v2 raw CSI 的静态场（逐房间实例的幅度衰落
图案）完美稳定且占方差主导——幅度模型可以（并且只能够）依赖它，身体扰动
（窗均 |Δ|/|CSI| 典型 2–20%）被静态图案"门控"，raw 域三任务近乎随机；Δ 域
（减空室基线）解锁（har 0.139→0.589）但空室基线在现实中不可采集——Δ 只能
作诊断探针，不能作训练协议（train/serving 一致性原则：训练时可用的一切
变换在部署时必须同样可得）。

本模块实现"部署可得"的观测口径：真实接收机中天然存在、不需要空室基线的
随机性——
  1) 子载波栅格偏移（残余载波频偏/采样钟偏的等效）：衰落零点沿频轴平移，
     每窗独立 δ ∈ ±freq_jitter 子载波（连续值，线性插值）
  2) 平滑射频响应 W(f)：天线/滤波器频率响应的设备间差异，实正平滑乘性
     图案，每窗每 RX 独立
  3) 相位口径（幅度模型无感，相位模型需要）：全局初相 φ0（残余 CFO）、
     子载波 SFO 斜坡、全窗慢漂移——每窗每 RX 独立
  4) AWGN（可选）：按 SNR 注入热噪声

设计约束：
  - 所有变换对 (静态场 + 身体扰动) 整体作用——身体扰动的相对结构（跨子
    载波/时变模式）原样保留；
  - 每窗独立随机 = 每窗是一次独立捕获会话（跨窗静态不可对齐，防记忆）；
  - 确定性：同一 (prod, t0, seed) 必然同一变换——读取即得，无需落盘、
    无需修改生成管线；变换参数可迭代而不重生成数据。

用法（训练侧）：
  rng = window_rng(prod, t0)
  csi_dev = apply_receiver_layer(csi_window, rng)
  # 可选噪声增强（训练时随机 SNR）：
  csi_dev = add_awgn(csi_dev, snr_db, rng)
"""
import numpy as np

RECEIVER_SEED = 20261210          # 观测层默认种子（与信道 RT 种子独立）


def window_rng(prod, t0, seed=RECEIVER_SEED):
    "每窗独立确定性的观测层 RNG（同 (prod,t0,seed) 必然同变换）。"
    key = (int(prod) * 1_000_003 + int(t0) * 131 + int(seed)) % (2 ** 31)
    return np.random.RandomState(key)


def _shift_freq(csi, delta):
    "沿子载波轴连续平移 δ 个 bin（线性插值，边界夹持）。csi (..., K) 复数。"
    K = csi.shape[-1]
    src = np.arange(K, dtype=np.float64) - delta
    lo = np.floor(src).astype(np.int64)
    frac = (src - lo).astype(csi.real.dtype)
    lo_c = np.clip(lo, 0, K - 1)
    hi_c = np.clip(lo + 1, 0, K - 1)
    shape = (1,) * (csi.ndim - 1) + (K,)
    a = np.take_along_axis(csi, np.broadcast_to(lo_c, shape), axis=-1)
    b = np.take_along_axis(csi, np.broadcast_to(hi_c, shape), axis=-1)
    return a * (1 - frac) + b * frac


def _smooth_response(rng, K, width=16, sigma_db=2.0):
    "平滑实正频率响应 W(f)（dB 域高斯平滑白噪声，零均值）。"
    n = rng.normal(size=K + width * 2)
    kernel = np.hanning(width * 2 + 1)
    kernel /= kernel.sum()
    s = np.convolve(n, kernel, mode='same')[width:width + K]
    s = (s - s.mean()) / max(s.std(), 1e-9)
    return 10 ** (s * sigma_db / 20.0)


def _phase_ops_single(csi_rx, rng, drift_rot=1.0):
    "单 RX 相位口径：初相 φ0 + SFO 斜坡 + 全窗慢漂移。csi_rx (T, K) 复数。"
    T, K = csi_rx.shape
    phi0 = rng.uniform(0, 2 * np.pi)
    sfo = rng.uniform(-0.25, 0.25) * np.pi
    drift = rng.uniform(-drift_rot, drift_rot) * 2 * np.pi
    t = np.linspace(0.0, 1.0, T)[:, None]
    k = ((np.arange(K) - K / 2) / (K / 2))[None, :]
    ph = phi0 + sfo * k + drift * t                     # (T, K) 相位场
    return csi_rx * np.exp(1j * ph)


def add_awgn(csi, snr_db, rng):
    "按窗平均信号功率的 SNR 注入复高斯噪声（原形返回新数组）。"
    p_sig = float((np.abs(csi) ** 2).mean())
    n_std = np.sqrt(p_sig / 10 ** (snr_db / 10) / 2.0)
    noise = (rng.normal(size=csi.shape) + 1j * rng.normal(size=csi.shape))
    return csi + (n_std * noise).astype(csi.dtype)


def apply_receiver_layer(csi, rng, freq_jitter=1.5, resp_sigma_db=2.0,
                         phase_ops=True, gain_jitter_db=0.0,
                         awgn_snr_db=None):
    """接收机等效观测层。csi (T, n_rx[, n_ant], K) complex → 同形 complex64。

    每窗调用一次（rng = window_rng(prod, t0)）；跨窗独立 = 独立捕获会话。
    v3 起 CSI 带 ULA 天线维（(T, n_rx, n_ant, K)）——每 (RX, 天线) 视作独立
    接收链，W(f)/相位/增益逐链独立抽取；抽取顺序 = RX 优先、天线次之，故
    3-D 输入（v2 口径）行为与旧版逐位一致。
    freq_jitter: 子载波栅格偏移上限（bin）；resp_sigma_db: W(f) dB 均匀
    尺度；phase_ops: 相位口径（幅度模型无感，开启无害）；gain_jitter_db:
    每 RX 增益抖动（channel_std 口径基本归一化掉，默认关）；awgn_snr_db:
    None = 不加噪。
    """
    out = np.asarray(csi, dtype=np.complex128)
    n_rx = out.shape[1]
    n_ant = out.shape[2] if out.ndim == 4 else 1
    K = out.shape[-1]
    if freq_jitter > 0:
        out = _shift_freq(out, float(rng.uniform(-freq_jitter, freq_jitter)))
    for ri in range(n_rx):
        for ai in range(n_ant):
            sl = ((slice(None), ri, slice(None)) if out.ndim == 3
                  else (slice(None), ri, ai))
            if resp_sigma_db > 0:
                out[sl] *= _smooth_response(rng, K,
                                            sigma_db=resp_sigma_db)[None, :]
            if phase_ops:
                out[sl] = _phase_ops_single(out[sl], rng)
            if gain_jitter_db > 0:
                out[sl] *= 10 ** (rng.uniform(-gain_jitter_db,
                                              gain_jitter_db) / 20.0)
    if awgn_snr_db is not None:
        out = add_awgn(out, float(awgn_snr_db), rng)
    return out.astype(np.complex64)
