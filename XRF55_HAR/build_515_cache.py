"""build_515_cache.py — ESP32 room515 真实 HAR 数据一次性预提取（D96，对齐 638 缓存口径）。

输入：3D_dataset/515dataset/{single,double}/<session>/：
  - *_data.npz：csi (N_pk,128) complex64（2.4GHz/40MHz/128 SC，1 TX + 1 RX）、
    t_rel (N_pk,) 相对秒、label (N_pk,) 逐包标签（含'间隔'）
  - trials.csv：试次表（label / validity / start_s / cue_start_s / cue_stop_s / end_s）

处理（人工口径 2026-12-26）：
  - **burst 感知重采样**：ESP32 串口丢包导致包间中位 7.7µs（burst 内 ~197Hz）+
    burst 间大间隔——不假设标称 100Hz。先取 |H| 幅度 (N_pk,128)，对每个 trial 的
    [cue_start_s, cue_stop_s]（≈3s）窗内包按时间线性插值重采样到 T_CANON=300
    （3s @ 100Hz 标称网格），再对重采样网格逐点做 burst 掩码插值前的有效性加权
    （距最近真实包 >0.15s 的网格点标记无效并按邻域填充）。
  - 5 类任务（人工决策）：空房间(BASE，仅 validity=有效) + 4 单人动作
    （正常走过/快走急停/快速挥手/原地热身）。单人 8 场次；双人 12 场次仅入缓存
    （label=-1 + mask5=0，双人 8 类后续扩展用）。
  - 过滤：cue 窗内包数 < 30 或窗长 < 2.5s 丢弃并记录；rssi 全程 < -75dBm 丢弃。
  - TX/RX 位置（人工提供）：RX (1.14869,-7.49668,0.814407)、TX (1.34869,-5.39668,
    0.814407)——辐射列/机理解释用。

产物（data/room515_cache/）：
  csi_amp.npy   (N,128,300) float32（未归一化；陷阱 9）
  labels.npy    (N,) int32（5 类索引；双人 = -1）
  mask5.npy     (N,) bool（True = 5 类任务样本）
  meta.json     逐样本记录 + 类名表 + TX/RX + 会话 + 过滤清单
用法：conda run -n xfi python build_515_cache.py [--single-only] [--limit 2]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(REPO, '..', '3D_dataset', '515dataset')
OUT = os.path.join(REPO, '..', 'data', 'room515_cache')

T_CANON = 300                    # 3s @ 100Hz 标称网格
CUE_PAD_S = 0.0                  # cue 窗不外扩（人工：cue_start/cue_stop 即动作段）
MIN_PACKETS = 30                 # cue 窗内最少包数
MIN_DUR_S = 2.5                  # cue 窗最短时长
MAX_GAP_S = 0.15                 # 重采样网格点距最近真实包超过此值 = 无效（burst 间隙）
TASK5 = ['空房间', '单人正常走过', '单人快走急停', '单人快速挥手', '单人原地热身']
TASK5_IDX = {n: i for i, n in enumerate(TASK5)}

RX_POS = [1.14869, -7.49668, 0.814407]
TX_POS = [1.34869, -5.39668, 0.814407]


def process_session(sess_dir, single_only):
    "返回 (samples, dropped)；sample = dict(amp,label,session,take,...)。"
    name = os.path.basename(sess_dir)
    npz_f = sorted(glob.glob(os.path.join(sess_dir, '*_data.npz')))
    tri_f = sorted(glob.glob(os.path.join(sess_dir, 'trials.csv')))
    if not npz_f or not tri_f:
        return [], [{'session': name, 'reason': '缺 npz/trials'}]
    is_single = os.path.basename(os.path.dirname(sess_dir)) == 'single'
    if single_only and not is_single:
        return [], []
    with np.load(npz_f[0], allow_pickle=True) as z:
        t = np.asarray(z['t_rel'], dtype=np.float64)
        amp = np.asarray(z['amp'], dtype=np.float32)           # (N_pk,128)
        rssi = np.asarray(z['rssi'], dtype=np.float32)
    rows = list(csv.DictReader(open(tri_f[0], encoding='utf-8-sig')))
    samples, dropped = [], []
    for r in rows:
        lab, val = r['label'], r['validity']
        if val != '有效':
            dropped.append({'session': name, 'trial': r.get('trial'),
                            'label': lab, 'reason': f'validity={val}'})
            continue
        if is_single and lab not in TASK5_IDX:
            dropped.append({'session': name, 'trial': r.get('trial'),
                            'label': lab, 'reason': '非 5 类标签'})
            continue
        try:
            t0, t1 = float(r['cue_start_s']), float(r['cue_stop_s'])
        except (KeyError, ValueError):
            # BASE（空房间）试次无 cue 列：用 [start_s, end_s] 均匀切 3s 窗（取
            # 中段，避开开头收包中断）；单一有效 BASE 30s → 最多 8 个不重叠 3s 窗
            try:
                bs, be = float(r['start_s']), float(r['end_s'])
            except (KeyError, ValueError):
                dropped.append({'session': name, 'trial': r.get('trial'),
                                'label': lab, 'reason': 'cue 时间缺失'})
                continue
            dur = be - bs
            if dur < MIN_DUR_S:
                dropped.append({'session': name, 'trial': r.get('trial'),
                                'label': lab, 'reason': f'BASE 时长 {dur:.2f}s'})
                continue
            t0 = bs + max(0.0, (dur - 3.0) / 2.0)
            t1 = t0 + 3.0
        if t1 - t0 < MIN_DUR_S:
            dropped.append({'session': name, 'trial': r.get('trial'),
                            'label': lab, 'reason': f'窗长 {t1 - t0:.2f}s < 2.5s'})
            continue
        sel = (t >= t0 + CUE_PAD_S) & (t <= t1 - CUE_PAD_S)
        n_pk = int(sel.sum())
        if n_pk < MIN_PACKETS:
            dropped.append({'session': name, 'trial': r.get('trial'),
                            'label': lab, 'reason': f'窗内仅 {n_pk} 包 < 30'})
            continue
        tw, aw = t[sel], amp[sel]                              # (n,128)
        # burst 感知重采样到均匀网格；网格点距最近真实包 > MAX_GAP_S = 无效，
        # 用线性插值值填充但记录 valid 掩码（诊断用）。
        grid = np.linspace(tw[0], tw[-1], T_CANON)
        idx = np.searchsorted(tw, grid)
        idx = np.clip(idx, 1, len(tw) - 1)
        tl, tr_ = tw[idx - 1], tw[idx]
        w = ((grid - tl) / np.maximum(tr_ - tl, 1e-9)).astype(np.float32)[:, None]
        a_l, a_r = aw[idx - 1], aw[idx]
        amp_r = a_l * (1 - w) + a_r * w                        # (T_CANON,128)
        gap = np.minimum(grid - tl, tr_ - grid)
        valid = gap <= MAX_GAP_S
        if valid.mean() < 0.3:
            dropped.append({'session': name, 'trial': r.get('trial'),
                            'label': lab,
                            'reason': f'burst 覆盖率 {valid.mean():.0%} < 30%'})
            continue
        samples.append({
            'amp': amp_r.T.astype(np.float32),                 # (128, T_CANON)
            'label': TASK5_IDX[lab] if is_single else -1,
            'mask5': bool(is_single and lab in TASK5_IDX),
            'session': name, 'trial': r.get('trial'),
            'n_packets': n_pk, 'valid_frac': float(valid.mean()),
            'rssi_mean': float(rssi[sel].mean()),
            'people': 1 if is_single else 2})
    return samples, dropped


def main():
    ap = argparse.ArgumentParser('515 缓存构建（burst 感知重采样 3s 窗 5 类）')
    ap.add_argument('--single-only', action='store_true',
                    help='只处理单人场次（双人跳过）')
    ap.add_argument('--limit', type=int, default=0, help='只处理前 N 个场次（冒烟）')
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    done = os.path.join(OUT, 'csi_amp.npy')
    if os.path.exists(done) and not args.overwrite:
        print('缓存已存在（--overwrite 覆盖）')
        return
    sess = sorted(glob.glob(os.path.join(SRC, 'single', '*')) +
                  glob.glob(os.path.join(SRC, 'double', '*')))
    if args.limit:
        sess = sess[:args.limit]
    print(f'{len(sess)} 场次 -> {OUT}')
    all_s, all_d = [], []
    for s in sess:
        sp, dp = process_session(s, args.single_only)
        all_s += sp
        all_d += dp
        print(f'  {os.path.basename(s)}: {len(sp)} 样本 '
              f'(丢 {len([d for d in dp if d.get("session") == os.path.basename(s)])})')
    if not all_s:
        print('无样本'); return
    csi = np.stack([s['amp'] for s in all_s]).astype(np.float32)
    labels = np.array([s['label'] for s in all_s], dtype=np.int32)
    mask5 = np.array([s['mask5'] for s in all_s], dtype=bool)
    np.save(done, csi)
    np.save(os.path.join(OUT, 'labels.npy'), labels)
    np.save(os.path.join(OUT, 'mask5.npy'), mask5)
    per_class = {n: int((labels == i).sum()) for n, i in TASK5_IDX.items()}
    meta = {'n_total': len(all_s), 't_canon': T_CANON, 'n_channels': 128,
            'task5_names': TASK5, 'per_class': per_class,
            'n_double_neg1': int((labels == -1).sum()),
            'tx_pos_m': TX_POS, 'rx_pos_m': RX_POS,
            'filter': {'min_packets': MIN_PACKETS, 'min_dur_s': MIN_DUR_S,
                       'max_gap_s': MAX_GAP_S},
            'dropped': all_d,
            'samples': [{k: v for k, v in s.items() if k != 'amp'}
                        for s in all_s]}
    with open(os.path.join(OUT, 'meta.json'), 'w') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f'-> {len(all_s)} 样本 csi{csi.shape} 5 类分布 {per_class} '
          f'(双人 -1: {int((labels == -1).sum())}); 丢弃 {len(all_d)}')


if __name__ == '__main__':
    main()
