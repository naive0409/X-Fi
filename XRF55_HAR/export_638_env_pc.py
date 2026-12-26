"""export_638_env_pc.py — room638 环境点云辐射列重生成（D96b；对齐 515 导出口径）。

背景：638 的 map.pcd 已由人工更新（2026-12-26，补扫/更符合采集时情况，坐标系未
变）；`build_room638_map.py` 已重建 `data/room638_map/map_cleaned.pcd`（24,661 点，
封门+剔外），但 `env_room638.npz`（25,183 点）是旧清洗版的产物——已过期。
本脚本从**新** map_cleaned.pcd 重生成与 `export_515_env_pc.py` 同 schema 的 npz：
  xyz / xyz_itx / xyz_itx_irx + itx/trx 标准化统计 + tx/rx/r_h + meta
收发位置（人工 CloudCompare 目测，meta 原值）：TX (5.66,-0.57,0.84)、
RX (2.3,3.6,0.32)（rx z 精度低）。R_H=5.0。
用法：conda run -n xfi python export_638_env_pc.py
"""
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(REPO, '..', 'data', 'room638_map', 'map_cleaned.pcd')
OUT = os.path.join(REPO, '..', 'data', 'room638_map')

TX_POS = np.array([5.66, -0.57, 0.84], dtype=np.float64)
RX_POS = np.array([2.3, 3.6, 0.32], dtype=np.float64)
R_H = 5.0


def load_pcd(path):
    pts, header = [], True
    with open(path, errors='ignore') as f:
        for line in f:
            if header:
                if line.startswith('DATA'):
                    header = False
                continue
            v = line.split()
            if len(v) >= 3:
                try:
                    pts.append([float(v[0]), float(v[1]), float(v[2]),
                                float(v[3]) if len(v) > 3 else 0.0])
                except ValueError:
                    break
    return np.asarray(pts, dtype=np.float32)


def main():
    pts = load_pcd(SRC)
    print(f'638 cleaned map: {len(pts)} 点; '
          f'x {pts[:,0].min():.2f}~{pts[:,0].max():.2f} '
          f'y {pts[:,1].min():.2f}~{pts[:,1].max():.2f} '
          f'z {pts[:,2].min():.2f}~{pts[:,2].max():.2f}')
    xyz = pts[:, :3]
    i_tx = np.where(np.hypot(xyz[:, 0] - TX_POS[0], xyz[:, 1] - TX_POS[1])
                    <= R_H, TX_POS[2], 0.0).astype(np.float32)
    i_rx = np.where(np.hypot(xyz[:, 0] - RX_POS[0], xyz[:, 1] - RX_POS[1])
                    <= R_H, RX_POS[2], 0.0).astype(np.float32)
    trx = np.stack([i_tx, i_rx], axis=1).astype(np.float32)
    np.savez(os.path.join(OUT, 'env_room638.npz'),
             xyz=xyz.astype(np.float32),
             xyz_itx=np.concatenate([xyz, i_tx[:, None]], axis=1).astype(np.float32),
             xyz_itx_irx=np.concatenate([xyz, trx], axis=1).astype(np.float32),
             itx_mean=np.array([float(i_tx.mean())], dtype=np.float32),
             itx_std=np.array([max(float(i_tx.std()), 1e-6)], dtype=np.float32),
             trx_mean=trx.mean(axis=0).astype(np.float32),
             trx_std=np.maximum(trx.std(axis=0), 1e-6).astype(np.float32),
             tx_xyz=TX_POS.astype(np.float32), rx_xyz=RX_POS.astype(np.float32),
             r_h=np.float32(R_H),
             meta=json.dumps({'source': os.path.abspath(SRC), 'n': int(len(pts)),
                              'tx': TX_POS.tolist(), 'rx': RX_POS.tolist(),
                              'R_H': R_H,
                              'note': 'regenerated D96b from updated map_cleaned.pcd '
                                      '(人工标定收发位置，CloudCompare 目测，rx z 精度低)'}))
    print(f'-> {os.path.join(OUT, "env_room638.npz")} '
          f'(I_tx 覆盖 {int((i_tx > 0).sum())} 点, I_rx 覆盖 {int((i_rx > 0).sum())} 点)')


if __name__ == '__main__':
    main()
