"""d100_mcnemar.py — D100 dual 协议逐类配对 McNemar（种子配对 + 融合消融）。

对同一 test 集（窗口完全一致，划分由 config seed 固定）上的两臂逐样本预测
构造每类 2×2 列联表（b=none错而臂对，c=none对而臂错），精确二项双侧检验。
种子配对：none/pc/mat7 各 3 种子（3407/3408/3409，train_seed 不同、划分相同）。
融合消融：mat7 concat vs film vs cross（s3407）。

输入：har_eval_results/<run>/preds_seen.npz / preds_unseen.npz（dump_preds.py）
输出：d100_mcnemar.json + 控制台表
"""
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, '..', 'XRF55_HAR', 'har_eval_results')
CLASSES = ['walk', 'walk_slow', 'jog', 'stand_idle', 'sit_down', 'stand_up',
           'fall', 'wave']
SEEDS = [3407, 3408, 3409]

# (组标签, 基臂run, 对照臂run)——种子内配对；fusion 组只在 s3407
PAIRS = []
for a in ['pc', 'mat7']:
    for sd in SEEDS:
        sfx = '_e60' if sd == 3407 else f'_s{sd}'
        PAIRS.append((f'{a}_vs_none_s{sd}', f'D100_typ8dual_none{sfx}',
                      f'D100_typ8dual_{a}{sfx}'))
for f in ['film', 'cross', 'mgate']:
    PAIRS.append((f'mat7_{f}_vs_concat', 'D100_typ8dual_mat7_e60',
                  f'D100_typ8dual_mat7_{f}_e60'))


def load(run, tname):
    z = np.load(os.path.join(RUNS, run, f'preds_{tname}.npz'))
    return z['preds'], z['labels']


def mcn(b, c):
    n = b + c
    if n == 0:
        return 1.0, 0
    k = min(b, c)
    p = min(1.0, 2 * stats.binom.cdf(k, n, 0.5))
    return p, (1 if b > c else -1 if c > b else 0)


def pair_table(p0, p1, y):
    "整体 + 逐类：b/c/p/方向。"
    b = int(((p0 != y) & (p1 == y)).sum())
    c = int(((p0 == y) & (p1 != y)).sum())
    rows = {}
    for ci, cname in enumerate(CLASSES):
        m = y == ci
        b_c = int(((p0[m] != y[m]) & (p1[m] == y[m])).sum())
        c_c = int(((p0[m] == y[m]) & (p1[m] != y[m])).sum())
        p, d = mcn(b_c, c_c)
        rows[cname] = {'b': b_c, 'c': c_c, 'p': round(p, 5), 'dir': d,
                       'delta': round(float((p1[m] == y[m]).mean()
                                            - (p0[m] == y[m]).mean()), 4)}
    p, d = mcn(b, c)
    return {'overall': {'b': b, 'c': c, 'p': round(p, 5), 'dir': d}, **rows}


def main():
    out = {}
    for label, r0, r1 in PAIRS:
        out[label] = {}
        for tname in ['seen', 'unseen']:
            p0, y0 = load(r0, tname)
            p1, y1 = load(r1, tname)
            assert len(p0) == len(p1) and (y0 == y1).all(), \
                f'{label}/{tname} 样本不对齐'
            out[label][tname] = pair_table(p0, p1, y0)
            o = out[label][tname]['overall']
            print(f"{label:22s} [{tname:6s}] overall b={o['b']} c={o['c']} "
                  f"p={o['p']:.2g} dir={o['dir']}")
    # ---- 种子聚合：mat7/pc vs none 的逐类方向一致性（unseen）
    agg = {}
    for a in ['pc', 'mat7']:
        agg[a] = {}
        for cname in CLASSES:
            ds = [out[f'{a}_vs_none_s{sd}']['unseen'][cname]['delta']
                  for sd in SEEDS]
            ps = [out[f'{a}_vs_none_s{sd}']['unseen'][cname]['p']
                  for sd in SEEDS]
            n_pos = sum(d > 0 for d in ds)
            agg[a][cname] = {'delta_per_seed': ds, 'n_pos': n_pos,
                             'min_p': min(ps)}
        print(f'\n== {a} vs none（unseen，3 种子聚合）==')
        for cname, v in agg[a].items():
            print(f"  {cname:12s} Δ {v['delta_per_seed']} 正向 {v['n_pos']}/3 "
                  f"min_p={v['min_p']:.3g}")
    dest = os.path.join(HERE, 'd100_mcnemar.json')
    json.dump(out, open(dest, 'w'), ensure_ascii=False, indent=1)
    print('->', dest)


if __name__ == '__main__':
    main()
