"""export_515_env_pc.py — room515 环境点云导出（真实采集，无材质；D96）。

Map_room515/map.pcd（68,089 点，Polycam 式 ascii，xyz+intensity）→
data/room515_map/env_room515.npz：
  xyz        (M,3) float32          模型主输入（pc 臂）
  xyz_itx    (M,4) float32          xyz + I_tx（pc_tx 臂；R_H=5.0 圆内 = z_tx）
  xyz_itx_irx(M,5) float32          xyz + I_tx + I_rx（扩展臂；RX=UE 不适用定位，
                                    但 HAR 任务中 RX 位置非标签，可用）
  itx_mean/std, trx_mean/std  float32  标准化统计（调用方 z-score 用）
  tx_xyz, rx_xyz, r_h, meta

无需房顶处理（真实扫描不含天花板外泄漏即保留原样；如需清理另行迭代）。
用法：conda run -n xfi python export_515_env_pc.py
"""
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(REPO, '..', '3D_dataset', '515dataset', 'Map_room515',
                   'map.pcd')
OUT = os.path.join(REPO, '..', 'data', 'room515_map')

RX_POS = np.array([1.14869, -7.49668, 0.814407], dtype=np.float64)
TX_POS = np.array([1.34869, -5.39668, 0.814407], dtype=np.float64)
R_H = 5.0


def load_pcd(path):
    "ascii PCD（x y z intensity）→ (M,4) float32。"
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
    os.makedirs(OUT, exist_ok=True)
    pts = load_pcd(SRC)                                    # (M,4)
    print(f'515 map: {len(pts)} 点; x {pts[:,0].min():.2f}~{pts[:,0].max():.2f} '
          f'y {pts[:,1].min():.2f}~{pts[:,1].max():.2f} '
          f'z {pts[:,2].min():.2f}~{pts[:,2].max():.2f}')
    xyz = pts[:, :3]
    i_tx = np.where(np.hypot(xyz[:, 0] - TX_POS[0], xyz[:, 1] - TX_POS[1])
                    <= R_H, TX_POS[2], 0.0).astype(np.float32)
    i_rx = np.where(np.hypot(xyz[:, 0] - RX_POS[0], xyz[:, 1] - RX_POS[1])
                    <= R_H, RX_POS[2], 0.0).astype(np.float32)
    itx_mean = np.array([float(i_tx.mean())], dtype=np.float32)
    itx_std = np.array([max(float(i_tx.std()), 1e-6)], dtype=np.float32)
    trx = np.stack([i_tx, i_rx], axis=1).astype(np.float32)
    trx_mean = trx.mean(axis=0)
    trx_std = np.maximum(trx.std(axis=0), 1e-6).astype(np.float32)
    np.savez(os.path.join(OUT, 'env_room515.npz'),
             xyz=xyz.astype(np.float32),
             xyz_itx=np.concatenate([xyz, i_tx[:, None]], axis=1).astype(np.float32),
             xyz_itx_irx=np.concatenate([xyz, trx], axis=1).astype(np.float32),
             itx_mean=itx_mean, itx_std=itx_std,
             trx_mean=trx_mean.astype(np.float32),
             trx_std=trx_std.astype(np.float32),
             tx_xyz=TX_POS.astype(np.float32), rx_xyz=RX_POS.astype(np.float32),
             r_h=np.float32(R_H),
             meta=json.dumps({'src': os.path.abspath(SRC), 'n': int(len(pts)),
                              'r_h': R_H,
                              'note': 'real captured map, no material cols'}))
    print(f'-> {os.path.join(OUT, "env_room515.npz")} '
          f'(I_tx 覆盖点 {int((i_tx > 0).sum())}, I_rx 覆盖点 {int((i_rx > 0).sum())})')


if __name__ == '__main__':
    main()
