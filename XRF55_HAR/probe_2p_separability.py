"""probe_2p_separability.py — v3 阶段 0a：pplcnt 1p vs 2p 理论可分上界探针（D88）。

问题：chver=4 语料的解析人体信道构造（LOS 阻挡 + 40 点镜面散射 CAL=0.0026 +
多径遮挡）下，1 人窗与 2 人窗在**理想观测**（已知逐径真值 + 真实人体轨迹 +
精确前向）下是否可分？若理想上界 ≈ 不可分，则 2p 失败 = 数据构造性缺失实锤，
人体保真度升级（v3 ①）优先级最高；若理想上界高度可分，2p 失败在下游表示/模型。

方法（非学习式，充分统计量直接判别）：
  对每个采样 (房间, 布局)：取同房间两个不同 1p 生产的真实人体轨迹
  body_points_p0.npy（世界系 40 点 × 300 帧），按生产前向逐人逐 RX 叠加：
    H_A = 基线 + 扰动(A)；H_B = 基线 + 扰动(B)；H_AB = 基线 + 扰动(A)+扰动(B)
  组 1p = A 单独；组 2p = A+B（两人几何并集）。五个理想观测量：
  ① 阴影深度（LOS）= 1 − mean_t los_blockage_series（逐人平均）
  ② 遮挡功率占比 = Σ_people Σ|a_k|²·(1−γ̄_k²) / Σ|a_k|²（多径遮挡，γ̄=逐径平均衰减）
  ③ 显著遮挡径数 = #{paths: 任一人穿透深度均值 ≥0.15m ≈ 3dB}
  ④ 扰动能量比 = ‖扰动(A)+扰动(B)‖²/‖扰动(A)‖²（饱和统计：两人独立应 ≈2×，饱和 ≈1×）
  ⑤ 被遮挡径顶点空间离散 = std(被遮挡径交互点 xy)/房间对角线（两人体 → 双簇 → 更大）
判别 = 每观测量在 1p 组与 2p 组之间的 rank-AUROC + Fisher d'。
  （零假设自检：扰动能量比的 null = "B 单独 vs A 单独"的同性质对照，应 ≈0.5。）

预注册判定（写于实验前）：
  最好（非饱和）观测量 AUROC ≥0.90 → 几何构造可分：2p 失败在下游表示/模型，
    人体保真度升级（v3 ①）优先级降低；
  最好 AUROC ≤0.65 → 构造性缺失实锤：两体差异在信道构造上不存在，
    人体保真度升级优先级最高（v3 ①）；
  0.65–0.90 → 灰区（部分可分，结合 pplcnt 实测 2p 0.17 综合判读）。

Run from XRF55_HAR/（只读 import sionna_gen——零修改）：
  conda run -n xfi python probe_2p_separability.py [--n-inst 150]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from tqdm import tqdm

REPO = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(REPO)
sys.path.insert(0, ROOT)

from sionna_gen.har_channel import (los_blockage_series, _pt_seg_dist,
                                    body_channel_model, path_occlusion_perturb,
                                    BODY_AREA_M2)
from sionna_gen.har_rt import subcarrier_freqs

SEQ_DIR = os.path.join(ROOT, 'sionna_har_dataset_v2', 'productions')
BASE_DIR = os.path.join(ROOT, 'sionna_har_dataset_v2', 'baselines')
T = 300                                   # 窗长（帧）
A_BODY = BODY_AREA_M2                     # 有效轮廓面积（标称；身份差异二阶）


def v2_1p_prods():
    "全部单人生产（保留 body_points）：dict(room, layout, dir)。"
    out = []
    for mp in sorted(glob.glob(os.path.join(SEQ_DIR, 'prod_*', 'meta.json'))):
        with open(mp) as f:
            m = json.load(f)
        if len(m.get('persons', [])) != 1:
            continue
        pdir = os.path.dirname(mp)
        if not os.path.exists(os.path.join(pdir, 'body_points_p0.npy')):
            continue
        out.append({'prod': int(m['seq_id']), 'room': int(m['room']),
                    'layout': int(m['layout']), 'dir': pdir})
    return out


def base_files(room, layout):
    b = os.path.join(BASE_DIR, f'room{room}_L{layout}')
    return (b + '.npz', b + '_paths.npz')


def load_instance(room, layout, prod_a, prod_b):
    "同房间两个 1p 生产 -> (基线/逐径真值/两人轨迹) 或 None。"
    bnp, pnp = base_files(room, layout)
    if not (os.path.exists(bnp) and os.path.exists(pnp)):
        return None
    with np.load(bnp) as f:
        base = {'csi': np.asarray(f['csi']), 'los_csi': np.asarray(f['los_csi']),
                'tx': np.asarray(f['tx']), 'rx': np.asarray(f['rx'])}
    with np.load(pnp) as f:
        paths = {'a': np.asarray(f['a']), 'tau': np.asarray(f['tau']),
                 'vert': np.asarray(f['vert'])}
    bpsA = np.load(os.path.join(prod_a['dir'], 'body_points_p0.npy'))[:T]
    bpsB = np.load(os.path.join(prod_b['dir'], 'body_points_p0.npy'))[:T]
    return {'base': base, 'paths': paths, 'bpsA': bpsA, 'bpsB': bpsB}


def perturb_total(inst, person_mask, freqs):
    "生产前向：逐人逐 RX 叠加（body_channel_model + path_occlusion_perturb）。"
    b = inst['base']; p = inst['paths']
    H = np.zeros((T, 7, 128), dtype=np.complex128)
    for pi in person_mask:
        bps = inst['bpsA'] if pi == 0 else inst['bpsB']
        for ri in range(7):
            H[:, ri, :] += body_channel_model(
                b['tx'], b['rx'][ri], bps, freqs,
                los_csi=b['los_csi'][ri], a_body=A_BODY)
            H[:, ri, :] += path_occlusion_perturb(
                b['tx'], b['rx'][ri], p['a'][ri], p['tau'][ri],
                p['vert'][ri], bps, freqs)
    return H


def path_diag(inst, bps_list):
    "逐路径诊断（房间多径集合）：平均穿透深度、显著遮挡标记、被遮挡交互点。"
    b = inst['base']; p = inst['paths']
    vert_att, n_blk = [], 0
    occl_frac = 0.0
    for ri in range(7):
        vert = p['vert'][ri]
        N, D, _ = vert.shape
        nodes = np.empty((N, D + 2, 3))
        nodes[:, 0] = b['tx']; nodes[:, 1:-1] = vert; nodes[:, -1] = b['rx'][ri]
        a = p['a'][ri].reshape(-1)
        p2 = a ** 2
        pen_mean = np.zeros(N)
        for bps in bps_list:                     # 两人取逐路径 max（几何并集）
            for j in range(N):
                d = _pt_seg_dist(bps, nodes[j, :-1], nodes[j, 1:])
                pen_mean[j] = max(pen_mean[j],
                                  float(np.maximum(0.30 - d.min(axis=1), 0.0).mean()))
        blk = pen_mean >= 0.15
        n_blk += int(blk.sum())
        occl_frac += float((p2[blk] * (1 - 10 ** (-(pen_mean[blk] / 0.30) * 2))).sum()
                           / max(p2.sum(), 1e-30))
        for j in np.flatnonzero(blk):
            vert_att.append(vert[j].mean(axis=0)[:2])
    disc = 0.0
    if vert_att:
        va = np.asarray(vert_att)
        rxxy = np.asarray(b['rx'])[:, :2]
        diag = float(np.linalg.norm(rxxy.max(0) - rxxy.min(0)))
        disc = float(np.linalg.norm(va - va.mean(axis=0), axis=1).std()
                     / max(diag, 1e-6))
    return n_blk, min(occl_frac, 1.0), disc


def los_diag(inst, bps_list):
    "① LOS 阴影深度：逐 RX 取多人 max（几何并集——遮挡更深的体主导），再均值。"
    b = inst['base']
    dep = []
    for ri in range(7):
        per = []
        for bps in bps_list:
            att = los_blockage_series(b['tx'], b['rx'][ri], bps)
            per.append(1.0 - float(att.mean()))
        dep.append(max(per))
    return float(np.mean(dep))


def perturb_energy(inst, person_mask, freqs, base_csi):
    "④ 扰动能量 = ‖H_pert‖²_F（复数）。"
    H = perturb_total(inst, person_mask, freqs) - base_csi
    return float((np.abs(H) ** 2).sum())


def auroc(pos, neg):
    "rank-AUROC（Mann-Whitney）。"
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind='mergesort')
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[:len(pos)].mean() - (len(pos) + 1) / 2) / len(neg))


def main():
    ap = argparse.ArgumentParser('pplcnt 1p vs 2p 理论可分上界探针（阶段 0a）')
    ap.add_argument('--n-inst', type=int, default=150)
    ap.add_argument('--seed', type=int, default=3407)
    args = ap.parse_args()
    rng = np.random.RandomState(args.seed)

    prods = v2_1p_prods()
    by_room = {}
    for p in prods:
        by_room.setdefault((p['room'], p['layout']), []).append(p)
    cand = [k for k, v in by_room.items()
            if len(v) >= 2
            and all(os.path.exists(x) for x in base_files(*k))]
    print(f'候选 (房间,布局) {len(cand)} 个（同房间 ≥2 个单人生产）')
    pick = [cand[i] for i in rng.permutation(len(cand))[:args.n_inst]]
    freqs = subcarrier_freqs()

    obs = {name: {'1p': [], '2p': [], 'null': []}
           for name in ('阴影深度LOS', '遮挡功率占比', '显著遮挡径数',
                        '扰动能量比', '顶点空间离散')}
    n_done = 0
    for room, layout in tqdm(pick, desc='instances'):
        pa, pb = by_room[(room, layout)][0], by_room[(room, layout)][1]
        inst = load_instance(room, layout, pa, pb)
        if inst is None:
            continue
        bcsi = inst['base']['csi'].astype(np.complex128)
        b_en = float((np.abs(bcsi) ** 2).sum())
        H_A = bcsi + perturb_total(inst, [0], freqs)
        H_B = bcsi + perturb_total(inst, [1], freqs)
        H_AB = bcsi + perturb_total(inst, [0, 1], freqs)
        eA = float((np.abs(H_A - bcsi) ** 2).sum())
        eB = float((np.abs(H_B - bcsi) ** 2).sum())
        eAB = float((np.abs(H_AB - bcsi) ** 2).sum())
        d_los1 = los_diag(inst, [inst['bpsA']])
        d1 = d_los1
        d2 = los_diag(inst, [inst['bpsA'], inst['bpsB']])
        n1, o1, disc1 = path_diag(inst, [inst['bpsA']])
        n2, o2, disc2 = path_diag(inst, [inst['bpsA'], inst['bpsB']])
        # 观测量（组 1p = A 单独；组 2p = A+B；null = B 单独 vs A 单独）
        obs['阴影深度LOS']['1p'].append(d1); obs['阴影深度LOS']['2p'].append(d2)
        obs['遮挡功率占比']['1p'].append(o1); obs['遮挡功率占比']['2p'].append(min(1.0, o2))
        obs['显著遮挡径数']['1p'].append(n1); obs['显著遮挡径数']['2p'].append(n2)
        obs['扰动能量比']['null'].append(eB / max(eA, 1e-30))
        obs['扰动能量比']['2p'].append(eAB / max(eA, 1e-30))
        obs['顶点空间离散']['1p'].append(disc1)
        obs['顶点空间离散']['2p'].append(disc2)
        n_done += 1
    print(f'完成实例 {n_done}')

    print(f"\n{'观测量':14s} {'AUROC(2p vs 1p)':>16s} {'d-prime':>9s} {'判定带':>10s}")
    best, best_name = 0.0, ''
    for name, d in obs.items():
        pos = np.asarray(d['2p'], dtype=np.float64)
        neg = (np.asarray(d['null'], dtype=np.float64) if name == '扰动能量比'
               else np.asarray(d['1p'], dtype=np.float64))
        au = auroc(pos, neg)
        dp = abs(pos.mean() - neg.mean()) / max(
            np.sqrt((pos.var() + neg.var()) / 2), 1e-12)
        band = ('可分' if au >= 0.90 else
                ('构造性缺失' if au <= 0.65 else '灰区'))
        print(f'{name:14s} {au:16.3f} {dp:9.2f} {band:>10s} '
              f'(1p {np.mean(neg):.4f} / 2p {np.mean(pos):.4f})')
        if name != '扰动能量比' and abs(au - 0.5) > abs(best - 0.5):
            best, best_name = au, name
    band = ('可分（几何构造携带 2p 信息——2p 失败在下游表示/模型）'
            if best >= 0.90 else
            ('构造性缺失实锤（人体保真度升级优先级最高）' if best <= 0.65
             else '灰区（部分可分，结合 pplcnt 实测 2p 0.17 综合判读）'))
    print(f'\n预注册判定（最佳非饱和观测量 {best_name} AUROC={best:.3f}）: {band}')


if __name__ == '__main__':
    main()
