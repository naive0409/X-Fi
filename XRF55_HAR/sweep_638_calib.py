"""sweep_638_calib.py — 638 pc_tx 臂收发坐标敏感性扫描（D96c，人工批准）。

问题：真实 638 上 pc_tx（xyz+I_tx）无增益（matched 0.383 vs none 0.395）。
候选原因之一 = Tx/Rx 人工目测坐标误差污染辐射列。本脚本对 rx z（±0.3m）与
tx/rx 水平（±0.5m）做扰动扫描：每个扰动重算 I_tx 列 → 落盘临时 env npz →
跑 matched 配方 pc_tx 臂 → 汇总 acc-扰动曲线。

基线（未扰动）= R638_pc_tx 0.383（results.json 已存）。
用法：conda run -n xfi python sweep_638_calib.py [--gpu 0]
"""
import argparse
import json
import os
import subprocess

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
BASE_NPZ = os.path.join(REPO, '..', 'data', 'room638_map', 'env_room638.npz')
TMP_DIR = os.path.join(REPO, '..', 'data', 'room638_map', 'calib_sweep')

# 基准坐标（与 env_room638.npz meta 一致）
RX0 = np.array([2.3, 3.6, 0.32])
TX0 = np.array([5.66, -0.57, 0.84])

# 扰动清单：(名称, rx 偏移 (dx,dy,dz), tx 偏移)
VARIANTS = [
    ('rx_z+0.3', (0, 0, +0.3), (0, 0, 0)),
    ('rx_z-0.3', (0, 0, -0.3), (0, 0, 0)),
    ('rx_x+0.5', (+0.5, 0, 0), (0, 0, 0)),
    ('rx_x-0.5', (-0.5, 0, 0), (0, 0, 0)),
    ('tx_x+0.5', (0, 0, 0), (+0.5, 0, 0)),
    ('tx_x-0.5', (0, 0, 0), (-0.5, 0, 0)),
    ('tx_y+0.5', (0, 0, 0), (0, +0.5, 0)),
    ('tx_y-0.5', (0, 0, 0), (0, -0.5, 0)),
]
R_H = 5.0


def write_variant_npz(name, rx_off, tx_off):
    with np.load(BASE_NPZ, allow_pickle=True) as f:
        xyz = np.asarray(f['xyz'], dtype=np.float32)
    rx = RX0 + np.asarray(rx_off, dtype=np.float64)
    tx = TX0 + np.asarray(tx_off, dtype=np.float64)
    i_tx = np.where(np.hypot(xyz[:, 0] - tx[0], xyz[:, 1] - tx[1]) <= R_H,
                    tx[2], 0.0).astype(np.float32)
    out = os.path.join(TMP_DIR, f'env_{name}.npz')
    trx = np.stack([i_tx, np.zeros_like(i_tx)], axis=1)
    np.savez(out, xyz=xyz,
             xyz_itx=np.concatenate([xyz, i_tx[:, None]], axis=1).astype(np.float32),
             xyz_itx_irx=np.concatenate([xyz, trx], axis=1).astype(np.float32),
             itx_mean=np.array([float(i_tx.mean())], dtype=np.float32),
             itx_std=np.array([max(float(i_tx.std()), 1e-6)], dtype=np.float32),
             trx_mean=trx.mean(axis=0).astype(np.float32),
             trx_std=np.maximum(trx.std(axis=0), 1e-6).astype(np.float32),
             tx_xyz=tx.astype(np.float32), rx_xyz=rx.astype(np.float32),
             r_h=np.float32(R_H),
             meta=json.dumps({'sweep': name, 'rx': rx.tolist(),
                              'tx': tx.tolist()}))
    return out


def main():
    ap = argparse.ArgumentParser('638 pc_tx 坐标敏感性扫描')
    ap.add_argument('--gpu', type=int, default=0)
    args = ap.parse_args()
    os.makedirs(TMP_DIR, exist_ok=True)
    results = {}
    for name, rx_off, tx_off in VARIANTS:
        npz = write_variant_npz(name, rx_off, tx_off)
        run = f'R638cal_{name.replace("+", "p").replace("-", "m")}'
        res = os.path.join(REPO, 'har_eval_results', run, 'results.json')
        if not os.path.exists(res):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
            cmd = ['conda', 'run', '-n', 'xfi', '--no-capture-output',
                   'python', 'har_room638_downstream.py',
                   '--method', 'har_scratch',
                   '--config', 'configs/har_room638_matched.yaml',
                   '--scene-mode', 'pc', '--env-source', 'pc_tx',
                   '--env-npz', npz, '--run-name', run]
            subprocess.run(cmd, env=env, check=True,
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        with open(res) as f:
            results[name] = json.load(f)['accuracy']
        print(f'{name:10s} acc {results[name]:.4f}', flush=True)
    out = os.path.join(REPO, 'har_eval_results', 'R638cal_sweep.json')
    with open(out, 'w') as f:
        json.dump({'baseline_R638_pc_tx': 0.383, 'results': results}, f, indent=2)
    print(f'-> {out}')


if __name__ == '__main__':
    main()
