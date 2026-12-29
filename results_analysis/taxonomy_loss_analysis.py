"""taxonomy_loss_analysis.py — 分类法合并/典型子集 + loss 汇总（CPU，xfi）。

输入：probs_cache/{split}__{arm}.npz（compute_probs.py 产物）
分类法：
  T10 原始 10 类
  T6  合并：行走(walk+walk_slow) 慢跑 站立 上肢(wave+type_keyboard)
      姿态转变(sit_down+stand_up+bend_pickup) 跌倒
  T4  广义：位移(walk+walk_slow+jog) 静态(stand_idle+sit_down+stand_up+
      bend_pickup) 上肢(wave+type_keyboard) 跌倒
  典型子集（不合并）：walk jog stand_idle wave sit_down stand_up fall
输出：taxonomy_results.json
"""
import json
import numpy as np
import os


HERE = os.path.dirname(os.path.abspath(__file__))

TAX = {
    'T10': {c: c for c in ['walk', 'walk_slow', 'jog', 'stand_idle', 'wave',
                           'type_keyboard', 'sit_down', 'stand_up', 'fall',
                           'bend_pickup']},
    'T6': {'walk': '行走', 'walk_slow': '行走', 'jog': '慢跑',
           'stand_idle': '站立', 'wave': '上肢活动',
           'type_keyboard': '上肢活动', 'sit_down': '姿态转变',
           'stand_up': '姿态转变', 'bend_pickup': '姿态转变', 'fall': '跌倒'},
    'T4': {'walk': '位移', 'walk_slow': '位移', 'jog': '位移',
           'stand_idle': '静态', 'sit_down': '静态', 'stand_up': '静态',
           'bend_pickup': '静态', 'wave': '上肢', 'type_keyboard': '上肢',
           'fall': '跌倒'},
}
TYPICAL = ['walk', 'jog', 'stand_idle', 'wave', 'sit_down', 'stand_up', 'fall']

ORDER = ['A_none', 'A_pc', 'A_onehot', 'A_pc_tx', 'A_mat6', 'A_mat7', 'A_mat8',
         'B_none', 'B_pc', 'B_C3_pc_map', 'B_C3b_none_map', 'B_C5_pc_ctr',
         'B_pctx_ctr', 'B_C6_gnn', 'B_gnn_ctr', 'B_mat8_ctr', 'B_ctr01',
         'B_ctr05', 'C_aug_pc', 'C_aug_mat8', 'C_aug_pc_tx']
SECTION_NONE = {'prod': {'A': 'A_none', 'B': 'B_none', 'C': 'C_aug_pc'},
                'room': {'A': 'A_none', 'B': 'B_none', 'C': 'C_aug_mat8'}}


def merge_metrics(probs, labels, tax):
    keys = sorted(set(tax.values()))
    idx = {k: i for i, k in enumerate(keys)}
    mp = np.zeros((len(probs), len(keys)), dtype=np.float64)
    ml = np.zeros(len(labels), dtype=np.int64)
    for c, k in tax.items():
        src = ['walk', 'walk_slow', 'jog', 'stand_idle', 'wave',
               'type_keyboard', 'sit_down', 'stand_up', 'fall',
               'bend_pickup'].index(c)
        mp[:, idx[k]] += probs[:, src]
        ml[labels == src] = idx[k]
    ce = float(-np.log(mp[np.arange(len(ml)), ml] + 1e-12).mean())
    pred = mp.argmax(axis=1)
    acc = float((pred == ml).mean())
    per = {k: float((pred[ml == idx[k]] == idx[k]).mean())
           for k in keys if (ml == idx[k]).any()}
    macro = float(np.nanmean(list(per.values())))
    return ce, acc, macro, per


def typical_macro(probs, labels):
    idx = ['walk', 'jog', 'stand_idle', 'wave', 'sit_down', 'stand_up',
           'fall']
    src = ['walk', 'walk_slow', 'jog', 'stand_idle', 'wave', 'type_keyboard',
           'sit_down', 'stand_up', 'fall', 'bend_pickup']
    sel = [src.index(c) for c in idx]
    pred = probs.argmax(axis=1)
    per = {c: float((pred[labels == s] == s).mean())
           for c, s in zip(idx, sel) if (labels == s).any()}
    return float(np.nanmean(list(per.values()))), per


def main():
    out = {}
    for split in ['prod', 'room']:
        out[split] = {}
        for arm in ORDER:
            p = os.path.join(HERE, 'probs_cache', f'{split}__{arm}.npz')
            if not os.path.exists(p):
                continue
            z = np.load(p)
            probs, labels = z['probs'], z['labels']
            vprobs, vlabels = z['val_probs'], z['val_labels']
            row = {}
            for tax_name, tax in TAX.items():
                ce, acc, macro, per = merge_metrics(probs, labels, tax)
                vce, _, _, _ = merge_metrics(vprobs, vlabels, tax)
                row[tax_name] = {'ce': ce, 'acc': acc, 'macro': macro,
                                 'val_ce': vce, 'per_class': per}
            tmac, tper = typical_macro(probs, labels)
            row['typical7_macro'] = tmac
            row['typical7_per_class'] = tper
            out[split][arm] = row
    json.dump(out, open(os.path.join(HERE, 'taxonomy_results.json'), 'w'),
              ensure_ascii=False, indent=1)
    print('-> taxonomy_results.json')
    for split in ['prod', 'room']:
        print(f'==== {split}（T10 / T6 / T4 acc；typical7 macro）')
        for arm in ORDER:
            if arm not in out[split]:
                continue
            r = out[split][arm]
            print(f"  {arm:16s} {r['T10']['acc']:.4f} {r['T6']['acc']:.4f} "
                  f"{r['T4']['acc']:.4f} | typ7 {r['typical7_macro']:.4f} | "
                  f"CE {r['T10']['ce']:.4f} valCE {r['T10']['val_ce']:.4f}")


if __name__ == '__main__':
    main()
