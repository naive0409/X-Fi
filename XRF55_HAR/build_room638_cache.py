"""build_room638_cache.py — Intel5300 room638 真实 HAR 数据一次性预提取（Phase PC-HAR）。

输入：3D_dataset/Intel5300_CSI_dat2csv/csi_csv/*.csv（1143 个，每 CSV = 3 秒动作样本）。
每 CSV：183 列 = Packet_ID, Timestamp_Low(µs, 32 位开机计数会回绕), Bfee_Count +
Tx1→Rx1/Rx2/Rx3 × 30 子载波 × (Real,Imag)（Rx-major、SC 升序，√SNR 缩放、相位未校正）。

处理（口径经人工确认，PROJECT_LOG §12.8/D67）：
  - 幅度表示 amp[c,t] = |H|（90 通道 = 3 RX × 30 SC；相位未校正不使用——与 Phase A
    XRF55 同源硬件同口径）
  - 时间戳 32 位回绕修复（np.unwrap 式累计 +2^32 µs）
  - 线性插值重采样到 T_CANON=1600（3.2s @500Hz 标称网格；实测中位 432Hz）
  - 短文件过滤（人工决策）：n_packets<100 或 duration<1.0s 丢弃并记录
  - 任务：13 类 HAR（人工决策排除暴力）；暴力样本仍入缓存（label=-1 + task13_mask=0）
  - TX/RX 位置（人工目测 CloudCompare 提供）写入 meta：TX 柜台 (5.66,-0.57,0.84)、
    RX 台式机 PCIe 位 (2.3,3.6,0.32)——机理解释用，非模型输入

产物（data/room638_cache/）：
  csi_amp.npy    (N, 90, 1600) float32（未归一化原始值——陷阱 9：归一化在模型内）
  labels.npy     (N,) int32（task13 类索引；暴力 = -1）
  task13_mask.npy(N,) bool
  meta.json      逐样本记录 + 类名表 + TX/RX 位置 + 过滤清单
用法：conda run -n xfi python build_room638_cache.py
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(REPO, '..', '3D_dataset', 'Intel5300_CSI_dat2csv', 'csi_csv')
OUT = os.path.join(REPO, '..', 'data', 'room638_cache')

T_CANON = 1600                # 重采样目标长度（3.2s @ 500Hz）
WRAP = 2 ** 32                # Timestamp_Low 32 位 µs 回绕周期
MIN_PACKETS = 100             # 短文件过滤（人工决策）
MIN_DUR_S = 1.0
N_CHANNELS = 90               # 3 RX × 30 SC

# 13 类 HAR（人工决策排除暴力）；顺序 = 类索引
TASK13 = ['standstill', 'walk', 'sit', 'standup', 'wave', 'bend', 'jump',
          'approach', 'leave', 'handshake', 'highfive', 'pointleft', 'pointright']
TASK13_IDX = {n: i for i, n in enumerate(TASK13)}
VIOLENCE = ('kicksim1', 'kicksim2', 'kicksim3', 'punchsim1', 'punchsim2', 'punchsim3',
            'push', 'kickleft', 'kickright', 'punchleft', 'punchright')

TX_POS = [5.66, -0.57, 0.84]      # 路由器（柜子台面，人工目测 CloudCompare）
RX_POS = [2.30, 3.60, 0.32]       # 台式机 PCIe 位（z 精度低，人工注明）


def unwrap_us(ts):
    "32 位 µs 计数回绕修复：相邻差 < -2^31 处累计 +2^32。"
    ts = ts.copy()
    d = np.diff(ts)
    wraps = np.concatenate([[0], np.cumsum(d < -WRAP / 2).astype(np.int64)]) * WRAP
    return ts + wraps


def parse_one(csv_path):
    """CSV → (amp (90,T_pk) f32, n_packets, duration_s)。"""
    df = pd.read_csv(csv_path)
    arr = df.to_numpy(dtype=np.float64)                  # (T, 183)
    ts = unwrap_us(arr[:, 1])
    dur = (ts[-1] - ts[0]) / 1e6
    re = arr[:, 3::2]                                    # (T, 90) Real
    im = arr[:, 4::2]                                    # (T, 90) Imag
    amp = np.sqrt(re ** 2 + im ** 2).T                   # (90, T) 幅度
    return amp.astype(np.float32), len(arr), float(dur)


def resample(amp, dur, t_canon=T_CANON):
    "按真实时长线性插值到固定长度（每通道独立）。"
    t_src = np.linspace(0.0, max(dur, 1e-6), amp.shape[1])
    t_dst = np.linspace(0.0, max(dur, 1e-6), t_canon)
    out = np.empty((amp.shape[0], t_canon), dtype=np.float32)
    for c in range(amp.shape[0]):
        out[c] = np.interp(t_dst, t_src, amp[c])
    return out


def main():
    ap = argparse.ArgumentParser('room638 HAR 缓存构建')
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, '*.csv')))
    assert files, f'{args.src} 无 CSV'
    os.makedirs(args.out, exist_ok=True)

    pat = re.compile(r'csi_(\d+)_(\d+)_session_([BC])_(\d+)_(\w+)\.csv$')
    kept, dropped, metas = [], [], []
    amps, labels, mask13 = [], [], []
    n_total = 0
    for fp in files:
        fname = os.path.basename(fp)
        m = pat.match(fname)
        if not m:
            dropped.append({'file': fname, 'reason': 'filename 不匹配'}); continue
        session, run, action = m.group(3), int(m.group(4)), m.group(5)
        violence = action in VIOLENCE
        label = TASK13_IDX.get(action, -1)               # 暴力 = -1
        amp, n_pk, dur = parse_one(fp)
        n_total += 1
        if n_pk < MIN_PACKETS or dur < MIN_DUR_S:
            dropped.append({'file': fname, 'reason':
                            f'短文件过滤（{n_pk} 包 / {dur:.2f}s < {MIN_PACKETS} 包 / '
                            f'{MIN_DUR_S}s）'}); continue
        amp_r = resample(amp, dur)
        amps.append(amp_r)
        labels.append(label)
        mask13.append(not violence)
        metas.append({'file': fname, 'session': session, 'run': run,
                      'action': action, 'violence': violence, 'label': label,
                      'n_packets': n_pk, 'duration_s': round(dur, 3)})

    csi = np.stack(amps)                                 # (N, 90, 1600) f32
    labels = np.asarray(labels, dtype=np.int32)
    mask13 = np.asarray(mask13, dtype=bool)
    np.save(os.path.join(args.out, 'csi_amp.npy'), csi)
    np.save(os.path.join(args.out, 'labels.npy'), labels)
    np.save(os.path.join(args.out, 'task13_mask.npy'), mask13)
    meta = {'n_total': n_total, 'n_kept': len(kept) if kept else len(metas),
            'n_dropped': len(dropped), 't_canon': T_CANON,
            'n_channels': N_CHANNELS, 'task13_names': TASK13,
            'n_task13': int(mask13.sum()),
            'per_class': {TASK13[i]: int(((labels == i) & mask13).sum())
                          for i in range(len(TASK13))},
            'n_violence': int((~mask13).sum()),
            'tx_pos_m': TX_POS, 'rx_pos_m': RX_POS,
            'filter': {'min_packets': MIN_PACKETS, 'min_dur_s': MIN_DUR_S},
            'dropped': dropped, 'samples': metas}
    with open(os.path.join(args.out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(f'缓存完成: {csi.shape} float32 -> {args.out}')
    print(f'保留 {len(metas)}（task13 {int(mask13.sum())} + 暴力 {int((~mask13).sum())}），'
          f'丢弃 {len(dropped)}（{sum(1 for d in dropped if "短文件" in d["reason"])} 短文件）')
    print('每类样本数:', meta['per_class'])


if __name__ == '__main__':
    main()
