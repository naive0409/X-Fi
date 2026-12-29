"""verify_phenomenon.py — 逐类配对 McNemar 检验：环境臂 vs none 现象是否真实。

原理：两臂在同一 test 集上逐样本配对；对每个类别 c，构造 2×2 列联表
  b = none错而环境臂对、c = none对而环境臂错
精确二项检验 P(X≥b | b+c, 0.5)（双倍小样本校正用精确二项）。
另汇总：跨臂一致性（某类在 k 个臂中显著为正的个数）。

用法（xfi）：conda run -n xfi python verify_phenomenon.py
输入：har_eval_results/<run>/preds_{prod,room}.npz
输出：mcnemar_results.json + 控制台表
"""
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), 'XRF55_HAR', 'har_eval_results')
CN = ['walk', 'walk_slow', 'jog', 'stand_idle', 'wave', 'type_keyboard',
      'sit_down', 'stand_up', 'fall', 'bend_pickup']

MATRIX = {
    'prod': [('none(确定性)', 'HAR96_none'), ('pc', 'HAR96_pc'),
             ('pc+ctr(C5)', 'HAR96_pc_ctr'), ('mat8', 'HAR95_prod_mat8')],
    'room': [('none(确定性)', 'HAR96_room_none'), ('pc', 'HAR96_room_pc'),
             ('pc+ctr(C5)', 'HAR96_room_pc_ctr'), ('mat8', 'HAR96_room_mat8')],
}


def load(run, split):
    z = np.load(os.path.join(RUNS, run, f'preds_{split}.npz'))
    return z['preds'], z['labels']


def mcnemar_exact(b, c):
    "精确二项 McNemar（双侧）。返回 p 值与方向（+ = 臂更好）。"
    n = b + c
    if n == 0:
        return 1.0, 0
    k = min(b, c)
    p = min(1.0, 2 * stats.binom.cdf(k, n, 0.5))
    return p, (1 if b > c else -1 if c > b else 0)


def main():
    out = {}
    for split, arms in MATRIX.items():
        base_run = arms[0][1]
        p0, y = load(base_run, split)
        print(f'==== {split}（none = {base_run}，n={len(y)}）')
        out[split] = {}
        for lbl, run in arms[1:]:
            p1, _ = load(run, split)
            assert len(p1) == len(p0) and all(y == np.load(
                os.path.join(RUNS, run, f'preds_{split}.npz'))['labels']), run
            row = {}
            for ci, c in enumerate(CN):
                m = y == ci
                a0, a1 = p0[m], p1[m]
                b = int(((a0 != ci) & (a1 == ci)).sum())   # none错→臂对
                cc = int(((a0 == ci) & (a1 != ci)).sum())  # none对→臂错
                pval, direction = mcnemar_exact(b, cc)
                row[c] = {'n': int(m.sum()), 'none_acc': float((a0 == ci).mean()),
                          'arm_acc': float((a1 == ci).mean()),
                          'delta_pp': round(float(100 * (a1 == ci).mean()
                                                  - 100 * (a0 == ci).mean()), 2),
                          'b_noneWrong_armRight': b, 'c_noneRight_armWrong': cc,
                          'p_mcnemar': round(pval, 5),
                          'significant_0.05': bool(pval < 0.05),
                          'direction': int(direction)}
            sig_pos = [c for c in CN if row[c]['significant_0.05']
                       and row[c]['direction'] > 0]
            sig_neg = [c for c in CN if row[c]['significant_0.05']
                       and row[c]['direction'] < 0]
            out[split][lbl] = row
            print(f'  -- {lbl}')
            for c in CN:
                v = row[c]
                flag = (' *' if v['significant_0.05'] else '')
                print(f"    {c:14s} Δ{v['delta_pp']:+6.2f}pp  McNemar p="
                      f"{v['p_mcnemar']:.4f}{flag}  (b={v['b_noneWrong_armRight']},"
                      f" c={v['c_noneRight_armWrong']}, n={v['n']})")
            print(f'    显著为正: {sig_pos} | 显著为负: {sig_neg}')
    with open(os.path.join(HERE, 'mcnemar_results.json'), 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('-> mcnemar_results.json')


if __name__ == '__main__':
    main()
